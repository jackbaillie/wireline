# Agent rules

- Write only inside the paths the task file lists.
- Every agent run needs a task file under `tasks/`; CI rejects runs without one.
- Explain non-obvious code in a comment above it.
- Prefer the smallest change that makes the failing test pass.
- Dashboard changes: run `php artisan test` before committing.
