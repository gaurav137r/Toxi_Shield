from toxishield.safety import assess_severity


def test_emergency_symptom_overrides_route():
    result = assess_severity("difficulty breathing", "Skin")
    assert result["level"] == "Emergency"
    assert "Call your local emergency number now" in result["action"]


def test_ingestion_is_urgent_even_without_symptoms():
    result = assess_severity("", "Ingestion")
    assert result["level"] == "Urgent assessment"


def test_absent_symptoms_are_not_a_safety_clearance():
    result = assess_severity("", "Skin")
    assert result["level"] == "Insufficient information"
    assert "does not establish" in result["rationale"]
