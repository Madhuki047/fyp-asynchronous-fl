"""Tests for automated scenario profiles and paired-condition guarantees."""

from src.flower_async.scenarios import build_scenario, delay_for, scheduled_connectivity_state


def test_b_and_d_share_the_same_seeded_delay_profile():
    scenario_b = build_scenario("B", 2026)
    scenario_d = build_scenario("D", 2026)
    for client_id in ("client_0", "client_1", "client_2"):
        for update_number in range(10):
            assert delay_for(scenario_b, client_id, update_number) == delay_for(scenario_d, client_id, update_number)


def test_c_and_d_share_the_same_connectivity_schedule():
    assert build_scenario("C", 2026)["connectivity_schedule"] == build_scenario("D", 2026)["connectivity_schedule"]


def test_disconnection_intervals_overlap_active_time_and_reconnect():
    profile = build_scenario("C", 2026)
    assert scheduled_connectivity_state(profile, "client_1", 1.0) == "disconnected"
    assert scheduled_connectivity_state(profile, "client_1", 4.0) == "connected"
    assert scheduled_connectivity_state(profile, "client_0", 1.0) == "connected"


def test_variable_delays_are_reproducible_and_bounded():
    profile = build_scenario("B", 2026)
    first = [delay_for(profile, "client_1", index) for index in range(12)]
    second = [delay_for(profile, "client_1", index) for index in range(12)]
    assert first == second
    assert set(first) <= {0.1, 0.2, 0.5, 1.0}
