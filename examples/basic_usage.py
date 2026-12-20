"""基础使用示例

运行前请先复制 .env.example 为 .env，并填入 LLM_MODEL_ID / LLM_API_KEY / LLM_BASE_URL。
"""

from hello_agents import HelloAgentsLLM, SimpleAgent


def main() -> None:
    llm = HelloAgentsLLM()
    agent = SimpleAgent(
        name="AI助手",
        llm=llm,
        system_prompt="你是一个简洁、准确的 AI 助手。",
    )

    reply = agent.run("你好！请用一句话介绍自己。")
    print(f"助手: {reply}")

    print("流式回复: ", end="", flush=True)
    for chunk in agent.stream_run("什么是 Agent？"):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
