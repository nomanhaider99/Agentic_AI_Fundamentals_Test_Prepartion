from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, function_tool, RunConfig, ModelSettings, MaxTurnsExceeded, ModelBehaviorError, RunHooks, AgentHooks
import os
from dotenv import load_dotenv
import json
from pydantic import BaseModel

load_dotenv()

API_URL=os.getenv("GEMINI_API_URL")
API_KEY=os.getenv("GEMINI_API_KEY")

external_client = AsyncOpenAI(
    api_key=API_KEY,
    base_url=API_URL
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client,
)

class MainAgentHooks(AgentHooks):
    def on_start(self, context, agent):
        print("Agent Started")
        return super().on_start(context, agent)
    def on_llm_start(self, context, agent, system_prompt, input_items):
        print("LLM Started")
        return super().on_llm_start(context, agent, system_prompt, input_items)
    def on_llm_end(self, context, agent, response):
        print("LLM Ended")
        return super().on_llm_end(context, agent, response)
    def  on_handoff(self, context, agent, source):
        print("Handoff Task to Another Agent")
        return super().on_handoff(context, agent, source)
    def on_tool_start(self, context, agent, tool):
        print("Starting a Tool")
        return super().on_tool_start(context, agent, tool)
    def on_tool_end(self, context, agent, tool, result):
        print("Tool is Ended")
        return super().on_tool_end(context, agent, tool, result)
    def on_end(self, context, agent, output):
        print("Agent Ended")
        return super().on_end(context, agent, output)

class CustomRunHooks(RunHooks):
    def on_agent_start(self, context, agent):
        print(f"{agent.name} Started")
        return super().on_agent_start(context, agent)
    def on_llm_start(self, context, agent, system_prompt, input_items):
        print(f"{agent.name} started working with LLM")
        return super().on_llm_start(context, agent, system_prompt, input_items)
    def on_llm_end(self, context, agent, response):
        print(f"{agent.name} ended working with LLM")
        return super().on_llm_end(context, agent, response)
    def on_handoff(self, context, from_agent, to_agent):
        print(f"{from_agent.name} handoffs tasks to {to_agent.name}")
        return super().on_handoff(context, from_agent, to_agent)
    def on_tool_start(self, context, agent, tool):
        print(f"{agent.name} is calling a tool: {tool.name}")
        return super().on_tool_start(context, agent, tool)
    def on_tool_end(self, context, agent, tool, result):
        print(f"{agent.name} is ended a tool: {tool.name} with the result: {result}")
        return super().on_tool_end(context, agent, tool, result)
    def on_agent_end(self, context, agent, output):
        print(f"{agent.name} Ended with the output: {output}")
        return super().on_agent_end(context, agent, output)


class FetchEmailsInputData (BaseModel):
    subject: str = None
    email: str = None  

class FetchedEmailsOutputData (BaseModel):
    from_email: str
    subject: str
    description: str

@function_tool
def fetch_emails (data: FetchEmailsInputData) -> FetchedEmailsOutputData:
    with open("emails.json", "r") as f:
        data = json.load(f)
    
    results: FetchedEmailsOutputData = []
    for item in data["emails"]:
        subject_match = data.subject.lower() in item["subject"].lower() if data.subject else True
        email_match = data.email.lower() == item["from_email"].lower() if data.email else True
        
        if subject_match and email_match:
            results.append(item)
    
    return results

email_reader_agent = Agent(
    name="Email Reader Agent",
    instructions="""
        You are an email reader agent 
        Your task is to call a function named fetch_emails() it will check email in json file and if exists it will return it. 
    """,
    model=model,
    tools=[
        fetch_emails
    ]
)

slack_email_transfer_agent = Agent(
    name="Slack Email Transfer Agent",
    instructions="""
        
    """,
    model=model
)

main_agent = Agent(
    name="Main Agent",
    instructions="""
        You are a main agent of an application,
        Your job is to tell the overview of the application and assign/handoff task to other agents based on user requirements.
    """,
    handoffs=[
        email_reader_agent,
        slack_email_transfer_agent
    ],
    model=model,
    hooks=MainAgentHooks()
)

model_settings = ModelSettings(
    temperature=0,
    top_p=1,
    max_tokens=150
)

config = RunConfig(
    model=model,
    model_settings=model_settings,
    tracing_disabled=True
)

def run_workflow(prompt: str) -> str:
    try:
        result = Runner.run_sync(
            starting_agent=main_agent,
            max_turns=12,
            input=prompt,
            run_config=config,
            hooks=CustomRunHooks()
        ) 
        return result.final_output
    
    except MaxTurnsExceeded as e: 
        result = {
            "status": "failed",
            "reason": "Agent could not answer within max allowed turns",
            "original_error": str(e)
        }
        return result
    except ModelBehaviorError as e:
        result = {
            "status": "failed",
            "reason": "Model did not follow expected behavior",
            "details": str(e)
        }
        return result
    except Exception as e: 
        return str(e)

user_input = input("Hello, How can I Help you?\n")
print(run_workflow(user_input))
