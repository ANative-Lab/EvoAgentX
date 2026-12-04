"""Run with CONTEXT_DEV_API_KEY set; requests consume Context API credits."""

from evoagentx.tools import ContextSearchToolkit

if __name__ == "__main__":
    toolkit = ContextSearchToolkit(num_search_pages=3)
    print(toolkit.get_tool("context_search")("Python release notes"))
