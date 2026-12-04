from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ai_engineer_project.agent.tools.base import BaseTool


class CalculatorArgs(BaseModel):
    """Validated input schema for basic arithmetic operations."""

    operation: Literal["add", "subtract", "multiply", "divide"] = Field(
        description="Arithmetic operation to perform on a and b."
    )
    a: float = Field(description="First operand.")
    b: float = Field(description="Second operand.")

    @model_validator(mode="after")
    def check_nonzero_divisor(self) -> CalculatorArgs:
        if self.operation == "divide" and self.b == 0:
            raise ValueError("Cannot divide by zero.")
        return self


class CalculatorTool(BaseTool[CalculatorArgs]):
    """Performs basic arithmetic operations on two numbers."""

    name = "calculator"
    description = "Perform basic arithmetic (add, subtract, multiply, divide) on two numbers."
    args_schema = CalculatorArgs

    def run(self, args: CalculatorArgs) -> dict[str, float]:
        operations = {
            "add": args.a + args.b,
            "subtract": args.a - args.b,
            "multiply": args.a * args.b,
        }
        result = args.a / args.b if args.operation == "divide" else operations[args.operation]
        return {"result": result}
