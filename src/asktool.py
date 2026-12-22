"""运行 uv run python src/asktool.py，观察模型何时调用计算器或日期工具。"""

import ast
import operator
import re
from datetime import datetime
from decimal import Decimal, DecimalException

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


@tool
def calculator(expression: str) -> str:
    """计算四则运算。expression 只含数字、小数点、+ - * / 和括号，例如 4*12 或 504-312。"""
    expression = expression.strip()
    if not re.fullmatch(r"[0-9.+*/() -]{1,200}", expression):
        return "错误：请使用不超过 200 个字符的四则运算表达式。"

    # 只处理白名单内的语法，绝不直接执行模型生成的代码。
    def calculate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Decimal(ast.get_source_segment(expression, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = calculate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATIONS:
            return OPERATIONS[type(node.op)](calculate(node.left), calculate(node.right))
        raise ValueError

    try:
        return str(calculate(ast.parse(expression, mode="eval").body))
    except ZeroDivisionError:
        return "错误：除数不能为零。"
    except (SyntaxError, ValueError, DecimalException):
        return "错误：无效的四则运算表达式。"


@tool
def get_current_date() -> str:
    """获取当前日期和星期几。当用户询问今天几号、今天星期几、现在日期时调用此工具。"""
    return datetime.now().strftime("%Y年%m月%d日 %A")


TOOLS = [calculator, get_current_date]
TOOL_MAP = {t.name: t for t in TOOLS}

SYSTEM_PROMPT = (
    "用中文简短回答。普通聊天直接回答，不要乱调工具。\n"
    "1. 当用户询问今天几号、今天星期几或当前日期时，调用 get_current_date 工具。\n"
    "2. 涉及任何算术或应用题时，严禁心算，必须调用 calculator 工具。\n"
    "3. 复杂应用题请分步调用 calculator：每一步只算一个简单的量"
    "（例如先算总数量、再算总成本、再算剩余数量和总收入、最后相减），"
    "不要强行写成一个长表达式。严格使用上一步工具返回的数值继续计算。\n"
    "4. 禁止重复提交完全相同的工具请求。\n"
    "5. 所有步骤算完后，只输出一句简短的中文结论，结束对话。"
)

CALC_TRIGGER_RE = re.compile(
    r"每人|平均分|平分|一共|还剩|剩下|净赚|利润|成本|总价|卖掉|花了|多少钱|[+*/×÷]|加上|减去|乘以|除以"
)


def ask(model, question: str) -> str:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=question),
    ]

    needs_calculation = (
        len(re.findall(r"\d+(?:\.\d+)?", question)) >= 2
        and bool(CALC_TRIGGER_RE.search(question))
    )

    # 模型提出调用请求，Python 执行工具，再把结果交回模型。
    for step in range(8):
        reply = model.invoke(messages)
        if reply.invalid_tool_calls:
            return "模型生成的工具参数无效，请换个问法。"
        if not reply.tool_calls:
            # 数量题若被直接口算，丢弃未验证的答案，要求模型重新调用计算器。
            if step == 0 and needs_calculation:
                print("未调用计算器，正在重新请求分步计算…")
                messages[-1] = HumanMessage(
                    content=f"严禁心算，请分步调用 calculator 计算以下问题，收到全部结果后再给出结论：{question}"
                )
                continue
            if needs_calculation and not any(isinstance(m, ToolMessage) for m in messages):
                return "模型未调用计算器，无法核实结果。"
            return reply.content

        messages.append(reply)
        for call in reply.tool_calls:
            name = call["name"]
            args = call["args"]
            print(f"调用工具 → {name} {args}")

            tool_fn = TOOL_MAP.get(name)
            if name == calculator.name and isinstance(args.get("expression"), str):
                result = calculator.invoke({"expression": args["expression"]})
            elif tool_fn is not None and name != calculator.name:
                result = tool_fn.invoke(args)
            else:
                result = "错误：未知工具或参数无效，请调用 calculator（需字符串参数 expression）或 get_current_date。"

            print(f"工具返回 → {result}")
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "达到模型调用次数上限，未生成最终回答。"


def main():
    llm = ChatOllama(model="qwen2.5:7b", temperature=0)
    model = llm.bind_tools(TOOLS)
    print("工具助手：支持计算器与日期查询（每轮独立，输入 exit 退出）")
    while True:
        try:
            question = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in ("exit", "quit"):
            break
        if question:
            print("助手：", ask(model, question))


if __name__ == "__main__":
    main()
    