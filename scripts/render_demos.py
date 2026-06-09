"""Render the analytic implicit scenes with sphere tracing and volume rendering.

    python -m scripts.render_demos
"""

from renderers.sphere_tracing import demo as sphere_tracing_demo
from renderers.volume_rendering import demo as volume_rendering_demo


def main():
    sphere_tracing_demo("sphere_tracing.png")
    volume_rendering_demo("volume_rendering.png")


if __name__ == "__main__":
    main()
