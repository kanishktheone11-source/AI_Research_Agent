from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool
import json
import textwrap  # <--- New tool to fix the long lines

load_dotenv()

# --- 1. Define the Structure ---
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

# --- 2. Setup Gemini ---
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",
    temperature=0
)

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# --- 3. Define the Prompt ---
prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant. Answer the user query using the tools provided.
            IMPORTANT: Output ONLY valid JSON matching this format:
            {format_instructions}
            """
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

tools = [search_tool, wiki_tool, save_tool]

agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt_template,
    tools=tools
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- 4. Main Execution & Formatting ---
if __name__ == "__main__":
    print("\n" + "="*40)
    print("🤖 AI RESEARCH AGENT")
    print("="*40)
    print("What topic should I research for you?")
    user_input = input("> ")

    full_prompt = f"Research '{user_input}'. Return a JSON object with 'topic', 'summary', and 'sources'."

    try:
        print(f"\n🔍 Researching '{user_input}'... (this may take a moment)\n")
        
        # Run the agent
        response = agent_executor.invoke({"query": full_prompt})
        
        # 1. Clean up the output string
        raw_output = response["output"]
        clean_json = raw_output.replace("```json", "").replace("```", "").strip()
        
        # 2. Convert JSON string to a Python Dictionary
        data = json.loads(clean_json)

        # 3. Format the Summary (The Magic Fix)
        # textwrap.fill breaks the long line into lines of 80 characters
        wrapped_summary = textwrap.fill(data['summary'], width=80)

        # 4. Create the Beautiful Text Report
        report_text = f"""RESEARCH REPORT
================================================================================
TOPIC: {data['topic']}
================================================================================

SUMMARY:
--------------------------------------------------------------------------------
{wrapped_summary}
--------------------------------------------------------------------------------

SOURCES:
"""
        # Add sources as bullet points
        for source in data.get('sources', []):
            report_text += f"- {source}\n"

        # 5. Save to File
        filename = "research_report.txt"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(report_text)
            
        # 6. Show Success
        print("\n" + "="*40)
        print(f"✅ SUCCESS! Report saved to: {filename}")
        print("="*40)
        print(report_text)
        print("="*40)

    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        if 'clean_json' in locals():
            print("\nRaw AI Output (for debugging):")
            print(clean_json)