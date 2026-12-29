"""Compatibility entry point for the existing build workflow."""

if __package__:
    from .verify_site import main
else:
    from verify_site import main


if __name__ == "__main__":
    main()
