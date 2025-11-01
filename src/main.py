"""
Main entry point for the application.
"""

from google import genai
from auth import check_environment, check_configuration
from helpers import TestVideo, transcribe_video
import config


def main():
    check_environment()
    config.client = genai.Client()
    check_configuration(config.client)

    transcribe_video(TestVideo.GDM_PODCAST_TRAILER_PT59S)


if __name__ == "__main__":
    main()
