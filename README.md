# CloseApps Premium

Repository bootstrap is complete. The licensing source workspace is currently delivered as a ZIP attachment in the ChatGPT conversation; it has **not yet been committed into this repository**.

Next repository step: unpack `CloseApps-Premium-Server-Integration.zip` into the repository root, review the source, then run the included GitHub Actions checks (`cargo fmt`, `cargo test`, and `cargo clippy`) before deployment.

The project is not production-ready yet. PostgreSQL repositories, API routes, account/OTP flow, device activation, lease-refresh orchestration, admin API, worker, payment integration, Windows DPAPI client, and Tauri plugin are still planned phases. Never commit private signing keys or production tokens.
