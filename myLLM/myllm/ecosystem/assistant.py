"""AssistantAgent: orchestrates memory + RAG + tools + model.

The orchestration flow for one user turn:

1. Build a system prompt describing the assistant + available tools.
2. Retrieve recent short-term memory (last few turns) and any relevant
   long-term memories.
3. If a RAG index is configured, retrieve top-k context chunks and prepend
   them to the user's prompt.
4. Render the full conversation and call ``model.generate`` (or a stub).
5. Post-process the model output: detect & run any tool calls, then append
   the assistant's final reply to memory.
6. Optionally summarise short-term memory into long-term.

If no model is provided (or model loading failed), the agent runs in
**stub mode**: it echoes the user's prompt and runs any tool calls it can
detect. This is useful for testing the ecosystem wiring end-to-end
without a trained checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

from ..config import ModelConfig
from ..finetune.conversation import Conversation
from ..inference.config import GenerationConfig  # torch-free
from .memory import Memory, MemoryStore
from .rag import SimpleRAG
from .tools import ToolCall, ToolRegistry


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful personal assistant. You can answer questions, "
    "use tools, and remember context from earlier in the conversation. "
    "When you need to use a tool, emit a tool call in one of these formats:\n"
    "  <tool>calculator|expression=2+2</tool>\n"
    "  {\"tool\": \"datetime\", \"args\": {}}\n"
    "Be concise and friendly."
)


@dataclass
class AssistantAgent:
    """Personal-assistant orchestrator.

    Attributes:
        model: Optional :class:`GPTModel`. If None, runs in stub mode.
        tokenizer: Tokenizer used to encode/decode for the model.
        memory: :class:`MemoryStore` for short/long-term memory.
        rag: Optional :class:`SimpleRAG` knowledge base.
        tools: :class:`ToolRegistry` of available tools.
        generation_config: Sampling parameters for the model.
        system_prompt: System prompt prepended to every conversation.
        max_short_term_in_prompt: How many recent turns to include in the prompt.
    """

    model: Optional[object] = None  # GPTModel | None
    tokenizer: Optional[object] = None
    memory: MemoryStore = field(default_factory=MemoryStore)
    rag: Optional[SimpleRAG] = None
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    generation_config: GenerationConfig = field(default_factory=GenerationConfig)
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_short_term_in_prompt: int = 8
    rag_top_k: int = 3
    device: Optional[str] = None

    # ------------------------------------------------------------------
    # Conversation state
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        # Persist the system prompt into short-term memory once.
        if not self.memory.short_term or self.memory.short_term[0].role != "system":
            self.memory.add_short_term("system", self.system_prompt)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def respond(self, user_input: str) -> str:
        """Process ``user_input`` and return the assistant's reply.

        Side effects:
        * Appends the user message to short-term memory.
        * Retrieves long-term memory + RAG context.
        * Generates a reply (model or stub).
        * Detects & runs tool calls in the reply.
        * Appends the final assistant reply to memory.
        """
        # 1. Save user input.
        self.memory.add_short_term("user", user_input)

        # 2. Retrieve long-term memories (keyword overlap).
        long_term = self.memory.get_long_term(query=user_input, limit=3)
        long_term_block = ""
        if long_term:
            long_term_block = (
                "Recalled memories:\n"
                + "\n".join(f"- {m.content}" for m in long_term)
                + "\n\n"
            )

        # 3. RAG retrieval.
        rag_block = ""
        if self.rag is not None:
            results = self.rag.search(user_input, top_k=self.rag_top_k)
            if results:
                rag_block = (
                    "Relevant context:\n"
                    + "\n\n".join(f"[{d.id}] {d.text}" for d, _ in results)
                    + "\n\n"
                )

        # 4. Build the augmented user prompt.
        augmented = f"{long_term_block}{rag_block}{user_input}"

        # 5. Generate reply.
        if self.model is not None and self.tokenizer is not None:
            reply = self._generate_with_model(augmented)
        else:
            # Stub mode: echo + mention tools.
            reply = self._stub_reply(augmented)

        # 6. Detect & run tool calls in the reply.
        annotated_reply, calls = self.tools.detect_and_run(reply)

        # 7. Append to memory.
        self.memory.add_short_term("assistant", annotated_reply)

        # 8. Maybe summarise.
        self.memory.summarise_if_needed(self._default_summariser, min_turns=12)

        # Append tool-call results to memory if any.
        for c in calls:
            self.memory.add_short_term(
                "tool",
                f"{c.name}({c.args}) -> {c.result if c.ok else 'ERROR: ' + (c.error or '')}",
            )

        return annotated_reply

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _generate_with_model(self, augmented_user: str) -> str:
        """Use the loaded model + tokenizer to generate a reply."""
        # Lazy-import torch + the generator (avoids hard torch dep at import time).
        from ..inference.generator import generate as model_generate
        # Build conversation: system + recent short-term turns.
        conv = Conversation()
        conv.add_system(self.system_prompt)
        recent = self.memory.get_short_term(n=self.max_short_term_in_prompt)
        # Skip the system entry we already added.
        for m in recent:
            if m.role == "system":
                continue
            if m.role == "user":
                conv.add_user(m.content)
            elif m.role == "assistant":
                conv.add_assistant(m.content)
        # The augmented user message (with RAG/memory context) goes last.
        conv.add_user(augmented_user)
        # Render prompt ending with the response marker.
        prompt_text = conv.render_prompt_for_next_assistant()
        prompt_ids = self.tokenizer.encode(prompt_text)
        gen_ids = model_generate(
            self.model,
            prompt_ids,
            config=self.generation_config,
            device=self.device,
        )
        # Strip the prompt portion.
        new_ids = gen_ids[len(prompt_ids) :]
        return self.tokenizer.decode(new_ids, skip_special=True).strip()

    def _stub_reply(self, augmented_user: str) -> str:
        """Fallback reply when no model is loaded."""
        return (
            f"[stub mode] I received: {augmented_user[:200]!r}. "
            "No model is loaded — install a checkpoint to enable real generation. "
            "I can still run tools: try `<tool>calculator|expression=2+2</tool>`."
        )

    def _default_summariser(self, memories: List[Memory]) -> str:
        """A trivial summariser: keeps the last user message and counts turns."""
        n_user = sum(1 for m in memories if m.role == "user")
        last_user = next(
            (m.content for m in reversed(memories) if m.role == "user"),
            "(no user message)",
        )
        return f"Summary of {n_user} turn(s). Last user request: {last_user[:120]}"

    # ------------------------------------------------------------------
    # Inspection / management
    # ------------------------------------------------------------------

    def history(self) -> List[Memory]:
        """Return the full short-term memory."""
        return list(self.memory.short_term)

    def reset(self) -> None:
        """Clear short-term memory and re-seed the system prompt."""
        self.memory.reset()
        self.memory.add_short_term("system", self.system_prompt)
