# Resource and evaluation definitions

- **Elapsed execution time (measured):** observed wall-clock seconds recorded from the server process start until the final recorded event. It includes local computation, Flower/Ray scheduling and configured application-level delay effects.
- **Client computation time (measured):** the client-reported `computation_seconds` for a completed local training job. It excludes the simulated communication delay applied by the server/application layer.
- **Accepted global update (measured event):** one valid client reply accepted by the asynchronous server. The server increments the global model version exactly once for this event.
- **Estimated communication payload (estimated):** tensor payload size calculated from parameter element counts and element sizes for model exchange. It excludes protocol framing, transport overhead and physical network traffic.
- **Injected communication delay (configured/simulated):** application-level delay selected by the scenario profile. It is not a measurement of network latency.
- **Version staleness (derived from recorded versions):** `server_version_before - client_base_version` at update processing time. It is distinct from elapsed time.
- **Recovery latency (measured from recorded events):** time from a reconnection event to the first accepted resumed update, recorded by `reconnection_to_first_accepted_update_seconds`. It describes resumed participation, not restored predictive performance.

The formal records contain all requested per-update validation trajectories and final held-out test metrics. Values are descriptive across three repetitions per scenario.
