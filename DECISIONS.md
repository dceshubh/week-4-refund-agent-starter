# Learner decisions

The app comes with a local trace recorder and sample order and policy tools. It uses Qwen3-4B through Ollama by default.

Fill in the choices after discussing them with the learner.

| Decision | Confirmed choice and reason |
| --- | --- |
| Observability backend | Built-in local recorder (`refund_agent/tracing.py` and the Gradio inspector). No account or keys, works offline. |
| First stage and feature | Stage 1: show policy version and retry count next to the run summary, demonstrated on order 105. |
| Project, region, and exported synthetic fields, if applicable | Not applicable (no hosted backend). |
| Acceptance checks | Order 105: Baseline shows 0 retries and no policy version; Fixed shows 1 retry and `refund-policy-v1`. Order 106: Fixed shows 1 retry and no policy version. Order 101 control: 0 retries on both. Existing tests still pass. |
| Stage 2 feature | Bounded policy-lookup retry in a separate `retry3` profile (shown as "Retry x3 (mine)"): timeouts only, 3 attempts, exponential backoff 25 ms then 50 ms, no eligibility validation. Baseline and Fixed unchanged. |
| Stage 2 acceptance checks | 105: retry3 recovers on attempt 2. 106: retry3 recovers on attempt 3 (Fixed defers), so the scenario's expected `review` makes evaluation Fail by design. 104: retry3 still approves wrongly (no validation). 101: no retries. |
