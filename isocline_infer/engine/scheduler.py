import time
import os

from isocline_infer.engine import overlap

from collections import deque

import torch

from isocline_infer.engine.batch import BatchItem

from isocline_infer.engine.request import InferenceRequest

from isocline_infer.engine.scheduler_config import (
    SchedulerConfig
)

from isocline_infer.memory.block_allocator import (
    OutOfBlocksError
)


class ContinuousBatchingScheduler:

    def __init__(
        self,
        executor,
        tokenizer,
        config=None
    ):

        self.executor = executor

        self.tokenizer = tokenizer

        self.config = config or SchedulerConfig()

        self.waiting = deque()

        self.running = {}

        self.finished = {}

        self.requests = {}

        self.iterations = 0

        self.total_generated_tokens = 0

        self.total_preemptions = 0

        self.total_scheduled_tokens = 0

        self.total_scheduled_requests = 0

        self.peak_running_requests = 0
        from isocline_infer.engine.decode_isolation import FLAG
        self.decode_isolation = (os.environ.get(FLAG,"0")=="1"
            and getattr(executor,"block_table_decode",False)
            and getattr(getattr(executor,"decode_graphs",None),"dynamic_block_graph",False)
            and getattr(executor,"graph_greedy",False))
        self.overlap = overlap.enabled()
        self.queued = None
        if self.overlap and (self.decode_isolation or not getattr(executor,"graph_greedy",False)):
            raise ValueError("Overlap needs greedy graph execution without decode isolation")
        self.isolation_streak = 0
        self.max_isolation_streak = 0
        self.isolated_steps = 0
        self.deferred_prefill_tokens = 0

    def submit(self, request: InferenceRequest):

        if request.request_id in self.requests:
            raise ValueError("Duplicate request ID")

        if not request.prompt_tokens:
            raise ValueError("Empty prompt")

        if request.max_new_tokens <= 0:
            raise ValueError("Invalid output length")

        vocab_size = self.executor.model.config.vocab_size

        if any(
            t < 0 or t >= vocab_size
            for t in request.prompt_tokens
        ):
            raise ValueError("Invalid prompt token")

        max_length = (
            len(request.prompt_tokens)
            + request.max_new_tokens - 1
        )

        if max_length > (
            self.executor.model.config
            .max_position_embeddings
        ):
            raise ValueError("Model context limit exceeded")

        total_slots = (
            self.executor.cache.num_blocks
            * self.executor.cache.block_size
        )

        # Reject requests that cannot complete
        # even if given the entire physical pool.
        if max_length > total_slots:

            raise ValueError(
                "Request exceeds total KV pool capacity"
            )

        request.prompt_tokens = list(
            request.prompt_tokens
        )

        request.arrival_time = time.perf_counter()

        self.requests[request.request_id] = request

        self.waiting.append(request)

    @property
    def has_work(self):

        return bool(self.waiting or self.running)

    def _available_blocks(self):

        prefix = self.executor.prefix

        evictable = sum(

            prefix.allocator.ref_count(
                entry.block_id
            ) == 1

            for entry in prefix.entries.values()
        )

        return (
            self.executor.cache.allocator.num_free
            + evictable
        )

    def _admit_waiting(self):

        while (

            self.waiting

            and len(self.running)
            < self.config.max_running_requests
        ):

            request = self.waiting.popleft()

            state = self.executor.create_request(
                request.request_id
            )

            request.state = state

            try:

                if self.config.enable_prefix_cache:

                    reused = self.executor.prefix.attach(
                        state,
                        request.known_tokens
                    )

                    request.reused_tokens += reused

            except Exception:

                self.executor.release_request(state)

                request.state = None

                self.waiting.appendleft(request)

                raise

            request.status = "running"

            self.running[request.request_id] = request

        self.peak_running_requests = max(
            self.peak_running_requests,
            len(self.running)
        )

    def _plan_batch(self, candidates=None):

        budget = self.config.max_batched_tokens

        available = self._available_blocks()

        items = []

        requests = []

        # Decode first. Within each class,
        # preserve oldest-request priority.
        ordered = sorted(

            self.running.values()
            if candidates is None
            else candidates,

            key=lambda r: (
                not r.is_decode,
                r.arrival_time
            )
        )

        for request in ordered:

            if budget <= 0:
                break

            pending = request.pending_tokens

            if pending <= 0:
                raise RuntimeError(
                    "Running request has no pending tokens"
                )

            if request.is_decode:

                count = 1

            else:

                count = min(
                    pending,
                    self.config.prefill_chunk_size,
                    budget
                )

            # Reduce a prefill chunk if physical
            # KV memory cannot accommodate it.
            while count > 0:

                needed = self.executor.additional_blocks(
                    request.state,
                    count
                )

                if needed <= available:
                    break

                count -= 1

            if count == 0:

                continue

            if request.is_decode:

                # Exactly one token is pending: the last one generated. If it
                # is still on the GPU, a placeholder is replaced there.
                tokens = [0] if request.inflight else request.output_tokens[-1:]

            else:

                start = request.computed_length

                tokens = request.known_tokens[
                    start:start + count
                ]

            items.append(
                BatchItem(request.state, tokens, is_decode=request.is_decode)
            )

            requests.append(request)

            available -= needed

            budget -= count

        return items, requests

    def _finish(self, request, reason):

        if request.state is not None:

            self.executor.release_request(
                request.state
            )

            request.state = None

        request.inflight = 0

        self.running.pop(
            request.request_id,
            None
        )

        request.status = (

            "cancelled"

            if reason == "cancelled"

            else "finished"
        )

        request.finish_reason = reason

        request.finish_time = time.perf_counter()

        self.finished[request.request_id] = request

    def cancel(self, request_id):

        request = self.requests.get(request_id)

        if request is None:
            return False

        if request_id in self.finished:
            return False

        self.waiting = deque(
            r for r in self.waiting
            if r.request_id != request_id
        )

        self._finish(request, "cancelled")

        return True

    def _preempt(self, request):

        if request.request_id not in self.running:
            raise RuntimeError("Request is not running")

        self.executor.release_request(
            request.state
        )

        request.state = None

        request.inflight = 0

        self.running.pop(request.request_id)

        request.preemptions += 1

        self.total_preemptions += 1

        request.status = "preempted"

        # Preserve original prompt and every
        # previously generated output token.
        self.waiting.append(request)

    def _recover_progress(self):

        if not self.config.enable_preemption:

            raise OutOfBlocksError(
                "No runnable work; preemption disabled"
            )

        if not self.running:
            raise RuntimeError("No active requests")

        # Guarantee progress for the oldest request.
        ordered = sorted(
            self.running.values(),
            key=lambda r: r.arrival_time
        )

        survivor = ordered[0]

        # Reclaim younger requests' private KV blocks
        # until the oldest request can make progress.
        for victim in reversed(ordered[1:]):

            self._preempt(victim)

            items, requests = self._plan_batch(
                candidates=[survivor]
            )

            if items:
                return items, requests

        items, requests = self._plan_batch(
            candidates=[survivor]
        )

        if not items:

            raise OutOfBlocksError(
                "Unable to make progress with one request"
            )

        return items, requests

    @torch.inference_mode()
    def step(self):

        if not self.has_work:
            return []

        if self.overlap:
            return self._step_overlapped()

        self._admit_waiting()

        items, requests = self._plan_batch()

        if not items:

            items, requests = self._recover_progress()

        deferred = 0
        if self.decode_isolation:
            from isocline_infer.engine.decode_isolation import isolated_indices
            selected=isolated_indices(items,self.executor.decode_graphs,
                self.executor.cache.block_size,self.isolation_streak,
                greedy=self.executor.graph_greedy)
            if selected is not None:
                deferred=sum(len(item.token_ids) for item in items if not item.is_decode)
                # Planning is side-effect free. The retained decode subset
                # is already within the validated token and block budgets.
                items=[items[i] for i in selected]
                requests=[requests[i] for i in selected]

        now = time.perf_counter()

        for request in requests:

            if request.first_scheduled_time is None:

                request.first_scheduled_time = now

        greedy = getattr(self.executor, "graph_greedy", False)
        logits = (self.executor.execute_batch(items, greedy=True)
                  if greedy else self.executor.execute_batch(items))

        self.iterations += 1
        if self.decode_isolation:
            from isocline_infer.engine.decode_isolation import next_streak
            self.isolation_streak=next_streak(self.isolation_streak,
                isolated=bool(deferred),has_prefill=any(not item.is_decode for item in items))
            self.max_isolation_streak=max(self.max_isolation_streak,self.isolation_streak)
            self.isolated_steps+=int(bool(deferred))
            self.deferred_prefill_tokens+=deferred

        scheduled_tokens = sum(
            len(item.token_ids)
            for item in items
        )

        self.total_scheduled_tokens += scheduled_tokens

        self.total_scheduled_requests += len(items)

        sample_rows = []

        sample_requests = []

        for row, (item, request) in enumerate(
            zip(items, requests)
        ):

            request.computed_work += len(
                item.token_ids
            )

            # Publish completed immutable blocks.
            # Includes generated history on later steps.
            # Skipped until another block is complete: nothing new to publish.
            if (
                self.config.enable_prefix_cache
                and self.executor.prefix.needs_publish(request.state)
            ):

                self.executor.prefix.publish(

                    request.state,

                    request.known_tokens[
                        :request.computed_length
                    ]
                )

            # Intermediate prefill chunks do not
            # generate output tokens.
            if request.pending_tokens == 0:

                sample_rows.append(row)

                sample_requests.append(request)

        if not sample_rows:

            return []

        if greedy:
            # One token per item, including intermediate prefill rows.
            # Those rows are never emitted; only sample_rows are eligible.
            token_ids = logits.tolist()
            sampled = [token_ids[row] for row in sample_rows]
        else:
            row_indices = torch.tensor(
                sample_rows, device=logits.device, dtype=torch.long
            )
            selected_logits = logits.index_select(0, row_indices)
            sampled = selected_logits.argmax(dim=-1).tolist()

        ready_time = time.perf_counter()

        events = []

        for request, token_id in zip(
            sample_requests,
            sampled
        ):

            request.output_tokens.append(token_id)

            request.token_times.append(ready_time)

            self.total_generated_tokens += 1

            if request.first_token_time is None:

                request.first_token_time = ready_time

            events.append(
                (request.request_id, token_id)
            )

            if (

                not request.ignore_eos

                and token_id in
                self.tokenizer.stop_token_ids
            ):

                self._finish(request, "stop")

            elif (

                len(request.output_tokens)
                >= request.max_new_tokens
            ):

                self._finish(request, "length")

        return events

    def _step_overlapped(self):
        """Queue the next step, then read the one before it."""

        previous, self.queued = self.queued, None

        self._admit_waiting()

        # Requests whose last token is already being computed need no more work.
        candidates = [
            r for r in self.running.values()
            if len(r.output_tokens) + r.inflight < r.max_new_tokens
        ]

        if candidates:

            items, requests = self._plan_batch(candidates)

            # Preempting is only allowed with nothing queued. Otherwise read
            # the running step first; it may finish requests and free blocks.
            if not items and previous is None:

                items, requests = self._recover_progress()

            if items:

                self.queued = self._queue_step(items, requests, previous)

        if previous is None:

            return []

        events = self._read_step(previous)

        if not self.running:

            # Only discarded rows are left in the queued step.
            self.queued = None

        return events

    def _queue_step(self, items, requests, previous):

        now = time.perf_counter()

        rows, positions, offset = [], [], 0

        for item, request in zip(items, requests):

            if request.first_scheduled_time is None:

                request.first_scheduled_time = now

            if request.inflight:

                rows.append(previous.row[request.request_id])

                positions.append(offset)

            offset += len(item.token_ids)

        tokens = self.executor.execute_batch(
            items,
            greedy=True,
            feed=(previous.tokens, rows, positions) if rows else None,
            wait=False
        )

        handle = self.executor.queue_read(tokens)

        self.iterations += 1

        self.total_scheduled_tokens += offset

        self.total_scheduled_requests += len(items)

        samples = []

        for row, (item, request) in enumerate(zip(items, requests)):

            request.computed_work += len(item.token_ids)

            # Intermediate prefill chunks do not generate output tokens.
            if request.pending_tokens == 0:

                request.inflight += 1

                samples.append((row, request, request.state))

        return overlap.RunningStep(
            items, requests, tokens, handle, samples,
            getattr(self.executor, "last_profile", None)
        )

    def _read_step(self, step):

        wait_start = time.perf_counter()

        token_ids = self.executor.read_tokens(step.handle)

        ready_time = time.perf_counter()

        if step.profile is not None:

            # Report the step that just finished, with this call's CPU phases.
            current = self.queued.profile if self.queued else {}

            self.executor.last_profile = {
                **step.profile,
                "forward_host_ms": current.get("forward_host_ms", 0.),
                "sync_wait_ms": (ready_time - wait_start) * 1000
            }

        events = []

        finished = []

        for row, request, state in step.samples:

            # Finished, cancelled or preempted since this step was queued.
            if request.state is not state:

                continue

            token_id = token_ids[row]

            request.inflight -= 1

            request.output_tokens.append(token_id)

            request.token_times.append(ready_time)

            self.total_generated_tokens += 1

            if request.first_token_time is None:

                request.first_token_time = ready_time

            events.append((request.request_id, token_id))

            if (
                not request.ignore_eos
                and token_id in self.tokenizer.stop_token_ids
            ):

                finished.append((request, "stop"))

            elif len(request.output_tokens) >= request.max_new_tokens:

                finished.append((request, "length"))

        if self.config.enable_prefix_cache:

            for item, request in zip(step.items, step.requests):

                # Every committed token is known by now, including the input
                # of the queued step: it is the token appended above.
                if (
                    request.state is item.state
                    and self.executor.prefix.needs_publish(request.state)
                ):

                    self.executor.prefix.publish(
                        request.state,
                        request.known_tokens[:request.computed_length]
                    )

        for request, reason in finished:

            self._finish(request, reason)

        return events

    def run_until_complete(self, max_steps=100000):

        steps = 0

        while self.has_work:

            if steps >= max_steps:

                raise RuntimeError(
                    "Scheduler exceeded step limit"
                )

            self.step()

            steps += 1

        return self.finished

    def stats(self):

        return {

            "waiting": len(self.waiting),

            "running": len(self.running),

            "finished": len(self.finished),

            "iterations": self.iterations,

            "generated_tokens": self.total_generated_tokens,

            "preemptions": self.total_preemptions,
            "decode_isolation_enabled": self.decode_isolation,
            "isolated_steps": self.isolated_steps,
            "deferred_prefill_tokens": self.deferred_prefill_tokens,
            "max_isolation_streak": self.max_isolation_streak,

            "peak_running_requests": (
                self.peak_running_requests
            ),

            "mean_batch_tokens": (

                self.total_scheduled_tokens
                / max(1, self.iterations)
            ),

            "mean_batch_requests": (

                self.total_scheduled_requests
                / max(1, self.iterations)
            ),

            "max_batch_tokens": (
                self.executor.max_batch_tokens
            ),

            "max_batch_requests": (
                self.executor.max_batch_requests
            )
        }