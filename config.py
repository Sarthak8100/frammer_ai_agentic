"""Static domain knowledge and runtime settings for the agentic pipeline."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional
    load_dotenv = None

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent

if load_dotenv is not None:
    load_dotenv(REPO_ROOT / ".env")


# --------------------------------------------------------------------------- #
# Domain knowledge (star schema of the Frammer analytics warehouse)
# --------------------------------------------------------------------------- #

TABLE_DESCRIPTIONS: dict[str, str] = {
    "dim_channel_client": "Channels and parent media companies. Clients and Brands.",
    "dim_date": "Calendar dimension. Month 1-12, Quarter 1-4. Time, dates, years, weeks.",
    "dim_input_type": "Type of raw video. Values: interview, news bulletin, special reports, speech, debate, podcast.",
    "dim_input_video": "Input video metadata: headline, source name, source URL.",
    "dim_language": "Language lookup. Values: en, hi, mr, mix, es, ar. Hindi, English.",
    "dim_output_type": "Output clip format. Values: Full Package, Key moments, Chapters, Summary.",
    "dim_output_video": "Output video headline only. Published_URL lives in fact_publish.",
    "dim_platform": "Platform lookup. YouTube, Facebook, Instagram, LinkedIn, Reels, Shorts, X, Threads.",
    "dim_user_team": "Users and their teams. Uploaders, staff.",
    "fact_data_quality": "Error log. failures, missing audio, corrupted files.",
    "fact_input_video_operations": "PIPELINE STEP 1 - Every upload event. Uploads, raw files, initial ingestion. Durations are HH:MM:SS.",
    "fact_output_video_operations": "PIPELINE STEP 2 - Every processed clip. Edits, cut video, final creations. Durations are HH:MM:SS.",
    "fact_publish_information": "PIPELINE STEP 3 - Every publish event. Social media posting, going live, billing. Durations are HH:MM:SS.",
}

KPI_DEFINITIONS: dict[str, str] = {
    "Chapters": "Measures segmented content creation.",
    "Key Moments": "Tracks highlight clip generation.",
    "Summary": "Measures short-form summarized outputs.",
    "My Key Moments": "Tracks user-customized highlights.",
    "Translation Rate": "Shows percentage of content translated to other languages.",
    "Translation Uplift": "Measures value gained from translation.",
    "Videos Uploaded": "Shows total content entering the AI pipeline.",
    "Videos Processed": "Measures how much content AI successfully processes.",
    "Upload to Process Rate": "Indicates efficiency of the processing stage.",
    "Process to Publish Rate": "Shows how much processed content gets published.",
    "End-to-End Rate": "Measures overall pipeline effectiveness.",
    "Publish Rate": "Indicates final publishing success.",
    "Health Score": "Summarizes overall system performance.",
    "Recoverable Hours": "Shows lost processing time that could be recovered.",
    "Billable Upside": "Indicates potential revenue from unused output.",
    "Stalled Outputs": "Detects content stuck in the pipeline.",
    "Average Publish Latency": "Measures delay between processing and publishing.",
    "Clip Multiplication": "Shows how many clips AI generates per video.",
    "Duration Compression": "Measures reduction from long videos to short clips.",
    "Platforms Reached": "Indicates distribution across publishing platforms.",
    "Data Completeness": "Shows reliability and quality of dataset.",
    "Publishing Dropout": "Detects content lost before publishing.",
    "Content Reuse Ratio": "Measures how well content is repurposed.",
    "Full Repurposing Rate": "Shows inputs converted to all output types.",
    "Weekend Publish Rate": "Tracks publishing behavior on weekends.",
    "Upload Duration / Long Video Uploads": "Indicates demand for AI video processing.",
    "Processing Time": "Measures speed of AI clip processing.",
    "Active Clients": "Indicates number of clients using the platform.",
    "Active Channels": "Shows number of active publishing channels.",
    "Total Videos": "Shows total content volume in the system.",
    "Total Duration": "Measures total hours of content processed.",
    "Videos Published": "Indicates total successful outputs.",
    "Drop-off %": "Shows percentage of content lost in pipeline.",
    "Avg Upload to Process Time": "Measures delay from upload to AI processing.",
    "Avg Process to Publish Time": "Measures delay from processing to publishing.",
    "Full Package": "Tracks full-length content output volume.",
}

# fact table -> {fk column: (referenced table, referenced column)}
FK_MAP: dict[str, dict[str, tuple[str, str]]] = {
    "fact_input_video_operations": {
        "Input_Video_ID": ("dim_input_video", "Input_Video_ID"),
        "Channel_ID": ("dim_channel_client", "Channel_ID"),
        "User_ID": ("dim_user_team", "User_ID"),
        "Input_Type_ID": ("dim_input_type", "Input_Type_ID"),
        "Output_Type_ID": ("dim_output_type", "Output_Type_ID"),
        "Language_ID": ("dim_language", "Language_ID"),
        "Upload_Date_ID": ("dim_date", "Date_ID"),
    },
    "fact_output_video_operations": {
        "Output_Video_ID": ("dim_output_video", "Output_Video_ID"),
        "Output_Type_ID": ("dim_output_type", "Output_Type_ID"),
        "Language_ID": ("dim_language", "Language_ID"),
        "Created_Date_ID": ("dim_date", "Date_ID"),
        "Fact_Input_ID": ("fact_input_video_operations", "Fact_Input_ID"),
    },
    "fact_publish_information": {
        "Platform_ID": ("dim_platform", "Platform_ID"),
        "Published_Date_ID": ("dim_date", "Date_ID"),
        "Fact_Output_ID": ("fact_output_video_operations", "Fact_Output_ID"),
    },
    "fact_data_quality": {
        "Video_ID": ("dim_input_video", "Input_Video_ID"),
        "Log_Date_ID": ("dim_date", "Date_ID"),
    },
}

PK_MAP: dict[str, str] = {
    "dim_channel_client": "Channel_ID",
    "dim_date": "Date_ID",
    "dim_input_type": "Input_Type_ID",
    "dim_input_video": "Input_Video_ID",
    "dim_language": "Language_ID",
    "dim_output_type": "Output_Type_ID",
    "dim_output_video": "Output_Video_ID",
    "dim_platform": "Platform_ID",
    "dim_user_team": "User_ID",
    "fact_input_video_operations": "Fact_Input_ID",
    "fact_output_video_operations": "Fact_Output_ID",
    "fact_publish_information": "Fact_Publish_ID",
    "fact_data_quality": "DQ_Log_ID",
}

# Column prefixes that indicate a raw surrogate key leaked into the result
# (i.e. the query forgot to JOIN the dimension table for a readable name).
RAW_ID_PREFIXES = (
    "CHANNEL_", "USER_", "LANG_", "PLAT_", "OTYPE_", "ITYPE_",
    "INVID_", "OUTVID_", "TEAM_", "CLIENT_",
)
MAX_RESULT_ROWS = 20_000


# --------------------------------------------------------------------------- #
# Runtime settings
# --------------------------------------------------------------------------- #

def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw).expanduser().resolve() if raw else default


def parse_api_keys(*raw_values: str) -> tuple[str, ...]:
    """Split comma/newline separated key lists and de-duplicate, keeping order."""
    keys: list[str] = []
    for raw in raw_values:
        if raw:
            keys.extend(p.strip() for p in re.split(r"[\r\n,]+", raw) if p.strip())
    return tuple(dict.fromkeys(keys))


@dataclass(frozen=True)
class Settings:
    db_path: Path
    data_dir: Path
    few_shot_path: Path
    chroma_path: Path
    use_chroma: bool
    model: str
    api_keys: tuple[str, ...]
    max_retries: int = 2          # extra generation attempts after the first
    few_shot_k: int = 3
    schema_top_k: int = 5
    kpi_top_k: int = 3
    history_turns: int = 5        # conversation turns kept per thread

    @property
    def max_attempts(self) -> int:
        return self.max_retries + 1

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            db_path=_env_path("GC_AGENTIC_DB_PATH", REPO_ROOT / "frammer_analytics.db"),
            data_dir=_env_path("GC_AGENTIC_DATA_DIR", REPO_ROOT / "data"),
            few_shot_path=_env_path("GC_AGENTIC_FEW_SHOT_PATH", REPO_ROOT / "few_shot_examples.json"),
            chroma_path=_env_path("GC_AGENTIC_CHROMA_PATH", PACKAGE_DIR / ".chroma_cache"),
            use_chroma=not _env_bool("GC_AGENTIC_DISABLE_CHROMA", False),
            model=os.getenv("GC_AGENTIC_MODEL", "gemini-2.5-flash"),
            api_keys=parse_api_keys(os.getenv("GEMINI_API_KEYS", ""), os.getenv("GEMINI_API_KEY", "")),
            max_retries=int(os.getenv("GC_AGENTIC_MAX_RETRIES", "2")),
        )
