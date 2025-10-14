import os
import sys
from contextlib import contextmanager


@contextmanager
def capture_output(output_file):
    """Capture all stdout and stderr while still showing in console"""

    class TeeOutput:
        def __init__(self, file, original_stream):
            self.file = file
            self.original_stream = original_stream

        def write(self, data):
            self.file.write(data)
            self.original_stream.write(data)
            self.file.flush()  # Ensure immediate writing

        def flush(self):
            self.file.flush()
            self.original_stream.flush()

    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # Save original stdout/stderr
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    # Open the output file
    with open(output_file, "w", encoding="utf-8") as f:
        # Replace stdout/stderr with our custom streams
        sys.stdout = TeeOutput(f, original_stdout)
        sys.stderr = TeeOutput(f, original_stderr)

        try:
            yield  # Let the code inside the with-block run
        finally:
            # Restore original streams
            sys.stdout = original_stdout
            sys.stderr = original_stderr
