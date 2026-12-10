#!/usr/bin/env python3
"""Dispatcher; the controller never imports a simulator in its own process."""
import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in {"prepare", "run", "analyze"}:
        raise SystemExit("Usage: run_sim2sim.py {prepare,run,analyze} [options]")
    operation = sys.argv.pop(1)
    if operation == "prepare":
        from sim2sim.prepare import main as command
    elif operation == "run":
        from sim2sim.runner import main as command
    else:
        from sim2sim.analyze import main as command
    command()


if __name__ == "__main__":
    main()
