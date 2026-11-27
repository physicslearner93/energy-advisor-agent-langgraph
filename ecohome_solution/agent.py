"""
EcoHome Energy Advisor agent.

The agent is an explicit LangGraph StateGraph (a ReAct loop):

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END
                  \--(no tool calls)--> END

* agent node: the LLM (with the tools bound) reads the system instructions, the request context and the
  conversation so far, then either answers or asks for one or more tool calls. On the first step a tool call
  is required, so answers are always based on retrieved data.
* tools node: runs the requested tools (LangGraph ToolNode) and returns their results as ToolMessages.
  Tool errors are returned to the LLM as messages instead of crashing the graph.
"""
import os
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from tools import TOOL_KIT

load_dotenv()


class AgentState(TypedDict):
    """Graph schema: the running message list plus bookkeeping for transparency."""
    messages: Annotated[List[BaseMessage], add_messages]
    llm_calls: int


class Agent:
    def __init__(self, instructions: str, model: str = "gpt-4o-mini", max_steps: int = 12,
                 temperature: float = 0.0):
        if not instructions or not instructions.strip():
            raise ValueError("Agent instructions must not be empty.")
        self.instructions = instructions
        self.model = model
        self.max_steps = max_steps

        # Initialize the LLM
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            base_url="https://openai.vocareum.com/v1",
            api_key=os.getenv("VOCAREUM_API_KEY"),
            max_retries=3,   # retries transient API errors with backoff
            timeout=60,
        )
        self.llm_with_tools = self.llm.bind_tools(TOOL_KIT)
        # First step: at least one tool call is required, so every answer is grounded in retrieved data
        # (in testing, the model sometimes answered "my solar" questions from general knowledge otherwise).
        self.llm_first_step = self.llm.bind_tools(TOOL_KIT, tool_choice="required")

        # Build the graph: schema, nodes and edges
        workflow = StateGraph(AgentState)
        workflow.add_node("agent", self._agent_node)
        workflow.add_node("tools", ToolNode(TOOL_KIT, handle_tool_errors=True))
        workflow.add_edge(START, "agent")
        workflow.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
        workflow.add_edge("tools", "agent")
        self.graph = workflow.compile()

    # ----------------------------------------------------------------------------------------------
    def _agent_node(self, state: AgentState) -> Dict[str, Any]:
        """Call the LLM with the system instructions in front of the conversation."""
        calls = state.get("llm_calls", 0)
        messages = [SystemMessage(content=self.instructions)] + state["messages"]
        if calls >= self.max_steps:
            # Safety stop: no more tool calls, answer with what has been gathered so far
            messages.append(SystemMessage(content=(
                "Step limit reached. Do not call any more tools. Give your best final answer now from the "
                "data already retrieved, and say which information could not be gathered.")))
            model = self.llm
        else:
            model = self.llm_first_step if calls == 0 else self.llm_with_tools
        try:
            response = model.invoke(messages)
        except Exception as e:  # noqa: BLE001 - surface API failures as a readable answer
            response = AIMessage(content=(
                "Sorry, I could not reach the language model to complete this request "
                f"({type(e).__name__}: {e}). Please try again in a moment."))
        return {"messages": [response], "llm_calls": calls + 1}

    @staticmethod
    def _build_context(context: Optional[str]) -> str:
        """Context awareness: always tell the model the current date/time so 'tomorrow' or 'Wednesday' work."""
        now = datetime.now()
        lines = [
            f"Current date and time: {now.strftime('%A, %Y-%m-%d %H:%M')} (local time).",
            "Resolve relative dates such as 'today', 'tomorrow', 'this week' or a weekday name from this date, "
            "and pass dates to tools in YYYY-MM-DD format.",
        ]
        if context:
            lines.append(context.strip())
        return "\n".join(lines)

    # ----------------------------------------------------------------------------------------------
    def invoke(self, question: str, context: str = None) -> Dict[str, Any]:
        """
        Ask the Energy Advisor a question about energy optimization.

        Args:
            question (str): The user's question about energy optimization
            context (str): Extra context, e.g. "Location: San Francisco, CA" or household details

        Returns:
            dict: the final graph state; response["messages"][-1].content is the advisor's answer, and the
            full message list shows every tool call and tool result.
        """
        if not question or not str(question).strip():
            raise ValueError("Question must not be empty.")

        messages: List[BaseMessage] = [
            SystemMessage(content=self._build_context(context)),
            HumanMessage(content=question),
        ]

        # Get response from the agent. The recursion limit is a second guard against endless tool loops.
        response = self.graph.invoke(
            input={"messages": messages, "llm_calls": 0},
            config={"recursion_limit": 2 * self.max_steps + 5},
        )
        return response

    def get_agent_tools(self):
        """Get list of available tools for the Energy Advisor"""
        return [t.name for t in TOOL_KIT]
