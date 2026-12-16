"""
Unit tests for Resume Parser Agent.

Uses MockLLM to test agent logic without calling real APIs.
"""

import pytest
import json
import tempfile
from unittest.mock import MagicMock, patch
from agent_core.base_agent import AgentInput, AgentOutput
from agent_core.tests.mock_llm import MockLLM
from agent_core.tests.test_helpers import assert_agent_output, assert_valid_agent_output


class TestResumeParserAgent:
    """Tests for ResumeParserAgent."""

    @pytest.fixture
    def agent(self):
        """Create agent with mocked LLM."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.resume_parser_agent import ResumeParserAgent

        agent = ResumeParserAgent()
        mock_llm = MockLLM(responses=[
            json.dumps({
                "name": "Jane Doe",
                "email": "jane.doe@email.com",
                "phone": "+1 (555) 123-4567",
                "location": "San Francisco, CA",
                "linkedin": "linkedin.com/in/janedoe",
                "github": "github.com/janedoe",
                "summary": "Senior Python developer with 7 years experience",
                "years_experience": 7,
                "current_title": "Senior Software Engineer",
                "skills": {
                    "languages": ["Python", "JavaScript", "SQL"],
                    "frameworks": ["FastAPI", "Django", "React"],
                    "tools": ["Docker", "Kubernetes", "Git"],
                    "soft_skills": ["leadership"]
                },
                "experience": [{"title": "Senior Software Engineer", "company": "TechCorp", "duration": "2021-present", "highlights": ["Led team of 5"]}],
                "education": [{"degree": "B.S. Computer Science", "institution": "UC Berkeley", "year": "2017"}],
                "certifications": ["AWS Solutions Architect"],
                "languages_spoken": ["English"]
            }),
            json.dumps({
                "fit_score": 85,
                "fit_label": "Good",
                "strengths": ["Python expertise", "FastAPI experience", "Kubernetes"],
                "gaps": ["No CI/CD mention"],
                "recommendation": "Hire",
                "recommendation_reason": "Strong technical match"
            })
        ])
        agent.get_llm = lambda **kwargs: mock_llm
        return agent

    def test_validate_input_valid(self, agent):
        """Test input validation passes for valid resume."""
        input = AgentInput(query="Jane Doe\njane@email.com\nSoftware Engineer")
        assert agent.validate_input(input) is True

    def test_validate_input_empty(self, agent):
        """Test input validation fails for empty resume."""
        input = AgentInput(query="")
        assert agent.validate_input(input) is False

    def test_parse_json_response_clean(self):
        """Test parsing clean JSON response."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.resume_parser_agent import parse_json_response

        text = '{"name": "Jane Doe", "years_experience": 7}'
        result = parse_json_response(text)
        assert result["name"] == "Jane Doe"
        assert result["years_experience"] == 7

    def test_parse_json_response_markdown(self):
        """Test parsing JSON wrapped in markdown code block."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.resume_parser_agent import parse_json_response

        text = '```json\n{"name": "Jane Doe"}\n```'
        result = parse_json_response(text)
        assert result["name"] == "Jane Doe"

    def test_parse_json_response_embedded(self):
        """Test parsing JSON embedded in text."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.resume_parser_agent import parse_json_response

        text = 'Here is the result: {"name": "Jane Doe"} end.'
        result = parse_json_response(text)
        assert result["name"] == "Jane Doe"

    def test_read_resume_text_txt(self, tmp_path):
        """Test reading text resume file."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.resume_parser_agent import read_resume_text

        txt_file = tmp_path / "resume.txt"
        txt_file.write_text("Jane Doe\nSoftware Engineer")

        text = read_resume_text(str(txt_file))
        assert "Jane Doe" in text
        assert "Software Engineer" in text

    @patch('pypdf.PdfReader')
    def test_read_resume_text_pdf(self, mock_pdf_reader, tmp_path):
        """Test reading PDF resume file."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.resume_parser_agent import read_resume_text

        pdf_file = tmp_path / "resume.pdf"
        pdf_file.write_bytes(b"dummy")

        # Mock pypdf
        mock_page = MagicMock()
        mock_page.extract_text.return_value = "Jane Doe\nSoftware Engineer"
        mock_reader = MagicMock()
        mock_reader.pages = [mock_page]
        mock_pdf_reader.return_value = mock_reader

        text = read_resume_text(str(pdf_file))
        assert "Jane Doe" in text

    def test_map_input_to_runnable_direct(self, agent):
        """Test mapping direct resume text to runnable input."""
        input = AgentInput(
            query="Jane Doe\nSoftware Engineer",
            context={"job_desc": "Python Developer"}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["resume_text"] == "Jane Doe\nSoftware Engineer"
        assert runnable_input["job_desc"] == "Python Developer"

    @patch('agents.resume_parser_agent.read_resume_text')
    def test_map_input_to_runnable_file(self, mock_read, agent):
        """Test mapping file path to runnable input."""
        mock_read.return_value = "Jane Doe\nSoftware Engineer"

        input = AgentInput(
            query="resume.txt",
            context={"job_desc": "Python Developer"}
        )
        runnable_input = agent.map_input_to_runnable(input)

        assert runnable_input["resume_text"] == "Jane Doe\nSoftware Engineer"
        mock_read.assert_called_once_with("resume.txt")

    def test_map_result_to_output(self, agent):
        """Test mapping result to AgentOutput."""
        result = {
            "profile": {
                "name": "Jane Doe",
                "current_title": "Senior Software Engineer",
                "years_experience": 7,
                "skills": {"languages": ["Python", "JavaScript"]},
                "summary": "Senior Python developer"
            },
            "fit": {
                "fit_score": 85,
                "fit_label": "Good",
                "strengths": ["Python", "FastAPI"],
                "gaps": ["No CI/CD"],
                "recommendation": "Hire",
                "recommendation_reason": "Strong match"
            }
        }
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Jane Doe" in output.result
        assert "Senior Software Engineer" in output.result
        assert "JOB FIT ANALYSIS" in output.result
        assert "Good" in output.result

    def test_map_result_to_output_no_fit(self, agent):
        """Test mapping result without fit analysis."""
        result = {
            "profile": {
                "name": "Jane Doe",
                "current_title": "Senior Software Engineer",
                "years_experience": 7,
                "skills": {"languages": ["Python"]},
                "summary": "Senior Python developer"
            },
            "fit": None
        }
        output = agent.map_result_to_output(result)

        assert output.success is True
        assert "Jane Doe" in output.result
        assert "JOB FIT ANALYSIS" not in output.result

    def test_map_result_to_output_empty(self, agent):
        """Test mapping empty result."""
        result = {"profile": {}, "fit": None}
        output = agent.map_result_to_output(result)

        assert output.success is False
        assert output.result == ""

    def test_agent_execute_direct(self, agent):
        """Test full agent execution with direct resume text."""
        input = AgentInput(
            query="Jane Doe\njane@email.com\nSenior Python Developer",
            context={"job_desc": "Python Developer"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "Jane Doe" in output.result

    def test_agent_execute_with_job_desc(self, agent):
        """Test agent execution with job description."""
        input = AgentInput(
            query="Jane Doe\nPython Developer",
            context={"job_desc": "Senior Python Developer with FastAPI"}
        )
        output = agent.execute(input)

        assert_valid_agent_output(output)
        assert output.success is True
        assert "JOB FIT ANALYSIS" in output.result


class TestResumeParserAgentCLI:
    """Tests for CLI integration."""

    def test_cli_creation(self):
        """Test CLI app is created without errors."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.resume_parser_agent import app

        assert app is not None

    def test_cli_commands(self):
        """Test CLI has expected commands."""
        import sys
        sys.path.insert(0, "../../shared/src")
        from agents.resume_parser_agent import app

        command_names = [cmd.name for cmd in app.registered_commands]
        assert "info" in command_names


class TestAgentInputOutput:
    """Tests for AgentInput/Output dataclasses."""

    def test_agent_output_to_dict(self):
        """Test AgentOutput serialization."""
        from agent_core.base_agent import AgentOutput

        output = AgentOutput(
            result="Parsed resume",
            success=True,
            metadata={"profile": {"name": "Jane"}, "fit": {"fit_score": 85}},
            tokens_used=200,
            latency_ms=400,
        )
        d = output.to_dict()

        assert d["result"] == "Parsed resume"
        assert d["success"] is True
        assert d["metadata"]["profile"]["name"] == "Jane"
        assert d["tokens_used"] == 200
        assert d["latency_ms"] == 400


# Integration tests (require real API keys)
@pytest.mark.integration
class TestResumeParserAgentIntegration:
    """Integration tests requiring real API keys."""

    def test_real_parse(self):
        """Test with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")

    def test_real_fit(self):
        """Test fit scoring with real LLM (requires API keys)."""
        pytest.skip("Requires real API keys")