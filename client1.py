import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
import json
load_dotenv()


SERVERS = {
    "math": {
        "transport": "stdio",
        "command": "C:\\Users\\Admin\\AppData\\Local\\Programs\\Python\\Python313\\Scripts\\uv.exe",
        "args": [
            "run",
            "fastmcp",
            "run",
            "D:\\MCP\\calculator_demo_server\\main.py",
        ],
    },
    "expenses": {
        "transport": "stdio",
        "command": "C:\\Users\\Admin\\AppData\\Local\\Programs\\Python\\Python313\\Scripts\\uv.exe",
        "args": [
            "run",
            "fastmcp",
            "run",
            "D:\\MCP\\fastmcp_demo_server\\expense_tracker.py",
        ],
    },
    "weather": {
        "transport": "stdio",
        "command": "C:\\Users\\Admin\\AppData\\Local\\Programs\\Python\\Python313\\Scripts\\uv.exe",
        "args": [   
            "run",
            "fastmcp",
            "run",
            "D:\\MCP\\global_tool\\weather.py",
        ],
    },
    # "manim_server": {
    #     "transport": "stdio",
    #     "command": "C:\\Users\\Admin\\AppData\\Local\\Programs\\Python\\Python313\\python.exe",
    #     "args": [
    #         "C:\\Users\\Admin\\Desktop\\forclaude\\manim-mcp-server\\manim_server.py",
    #     ],
    #     "env": {
    #         "MANIM_EXECUTABLE": "C:\\Users\\Admin\\AppData\\Local\\Programs\\Python\\Python313\\Scripts\\manim.exe"
    #     }
    # }
}

async def main():
    print("Creating MCP client...")
    client = MultiServerMCPClient(SERVERS)
    print("Connecting to servers...")
    tools = await client.get_tools()
    print("Connected to servers. Available tools:") 
   
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    main_tools = {}
    for tool in tools:
        main_tools[tool.name] = tool
    
    llm_with_tools = llm.bind_tools(tools)
    # prompt = "What is capital of France?  and what is sum of 4k and 5k? and what is the total expenses for this month if I spent 200 on groceries, 150 on utilities, and 300 on entertainment? Please use the appropriate tools to answer these questions. and what is reminder of 40 divided by 13?"
    # prompt = "Draw a triagle with rotating aniation using manim and save the video with name triangle.mp4"
    # prompt = "What is the current weather in New York City? and what is sum of 4k and 5k? and what is the total expenses for this month if I spent 200 on groceries, 150 on utilities, and 300 on entertainment? Please use the appropriate tools to answer these questions. and what is reminder of 40 divided by 13?"
    prompt = "What is the current weather in  Varanasi City?"

    response = await llm_with_tools.ainvoke(prompt)
    if not response.tool_calls:
        print(f"LLM response: {response.content}")
        return
    tool_messages = []
    for tool_call in response.tool_calls:

        tool_name = tool_call['name']
        tool_args = tool_call['args']
        print(f"Invoking tool {tool_name} with arguments {tool_args}...")
        tool_response = await main_tools[tool_name].ainvoke(tool_args)
        tool_messages.append(ToolMessage(content=json.dumps(tool_response), tool_call_id=tool_call['id']))

    final_output = await llm_with_tools.ainvoke([prompt, response, *tool_messages])
    print(f"Final output: {final_output.content}")
    
if __name__ == "__main__":
    asyncio.run(main())

