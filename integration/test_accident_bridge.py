from types import SimpleNamespace
from unittest.mock import patch

from integration.accident_bridge import AccidentBridge


def test_accident_bridge():

    # Simulated confirmed incident from Member 1.
    incident = SimpleNamespace(
        confirm_frame=150,
        onset_frame=120,
        impact_frame=135,
        zone=(100, 120, 400, 350),
        suspects={
            1: {
                "near_impact_zone": True,
                "anomalies": {
                    "lost_in_impact": 4.5
                }
            },
            2: {
                "near_impact_zone": True,
                "anomalies": {
                    "contact_with_1": 4.2
                }
            }
        }
    )

    # Simulated LiveMonitor.
    monitor = SimpleNamespace(incidents=[incident])

    # Create bridge for registered camera.
    bridge = AccidentBridge("CAM001")

    # Mock workflow: do not send a real email.
    with patch(
        "integration.accident_bridge.run_accident_workflow",
        return_value=True
    ) as mock_workflow:

        results = bridge.process_new_incidents(monitor)

        assert len(results) == 1
        assert results[0]["success"] is True

        accident = results[0]["incident"]

        assert accident["camera_id"] == "CAM001"
        assert accident["latitude"] == 14.4644
        assert accident["longitude"] == 75.9218
        assert accident["suspect_vehicle_ids"] == [1, 2]

        # Ensure workflow is called exactly once.
        mock_workflow.assert_called_once()

        # Processing the same incident again must not duplicate it.
        second_results = bridge.process_new_incidents(monitor)

        assert second_results == []
        mock_workflow.assert_called_once()

    print("\nALL INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    test_accident_bridge()
