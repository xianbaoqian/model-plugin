# SPDX-License-Identifier: Apache-2.0
"""Out-of-tree Spark3 model support for vLLM.

Keep this module deliberately light. vLLM imports the plugin entry point in
front-end, engine, inspection, and worker processes; the model remains lazy.
"""

__all__: list[str] = []
