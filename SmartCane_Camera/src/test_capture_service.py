from capture_service import CaptureService


def main():

    service = CaptureService(
        capture_interval_seconds=30,
        capture_root="captures"
    )

    service.run()


if __name__ == "__main__":
    main()