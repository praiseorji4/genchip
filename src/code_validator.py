"""
Code Parser and Validator for GenCHiP
AST-based validation to ensure LLM-generated code is safe and valid.
"""
import ast
import re
from typing import List, Tuple, Optional


class CodeValidator:
    """
    Validates LLM-generated code using AST parsing.
    
    Ensures:
    - Only allowed function calls (move)
    - No loops, conditionals, imports, or function definitions
    - Valid syntax
    """
    
    def __init__(self):
        """Initialize validator."""
        self.allowed_functions = {'move'}
        self.forbidden_nodes = {
            ast.For, ast.While, ast.If, ast.FunctionDef, ast.AsyncFunctionDef,
            ast.ClassDef, ast.Import, ast.ImportFrom, ast.With, ast.AsyncWith,
            ast.Try, ast.ExceptHandler, ast.Lambda, ast.Attribute,
ast.Subscript, ast.Assign, ast.AugAssign
        }
    
    def extract_code_from_response(self, response: str) -> str:
        """
        Extract Python code from LLM response.
        
        Handles cases where LLM returns:
        - Pure code
        - Code with markdown fences (```python ... ```)
        - Code with explanations
        
        Args:
            response: Raw LLM response
        
        Returns:
            Extracted Python code
        """
        # Remove markdown code fences
        code = response.strip()
        
        # Pattern 1: ```python ... ```
        python_fence_pattern = r'```python\s*(.*?)\s*```'
        matches = re.findall(python_fence_pattern, code, re.DOTALL)
        if matches:
            code = matches[0].strip()
        else:
            # Pattern 2: ``` ... ```
            generic_fence_pattern = r'```\s*(.*?)\s*```'
            matches = re.findall(generic_fence_pattern, code, re.DOTALL)
            if matches:
                code = matches[0].strip()
        
        # Remove leading/trailing whitespace
        code = code.strip()
        
        # Remove any explanatory text before/after code
        # Keep only lines that look like function calls or blank lines
        lines = code.split('\n')
        code_lines = []
        in_code_block = False
        
        for line in lines:
            stripped = line.strip()
            # Start of code block: contains 'move('
            if 'move(' in stripped:
                in_code_block = True
            
            # Include line if it's in code block or is blank
            if in_code_block or not stripped:
                code_lines.append(line)
        
        return '\n'.join(code_lines).strip()
    
    def validate_syntax(self, code: str) -> Tuple[bool, Optional[str]]:
        """
        Check if code has valid Python syntax.
        
        Args:
            code: Python code string
        
        Returns:
            (is_valid, error_message)
        """
        try:
            ast.parse(code)
            return True, None
        except SyntaxError as e:
            return False, f"Syntax error: {e}"
    
    def validate_ast(self, code: str) -> Tuple[bool, Optional[str]]:
        """
        Validate code using AST analysis.
        
        Checks:
        - No forbidden node types (loops, conditionals, etc.)
        - Only allowed function calls
        
        Args:
            code: Python code string
        
        Returns:
            (is_valid, error_message)
        """
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"Cannot parse code: {e}"
        
        # Check for forbidden node types
        for node in ast.walk(tree):
            # Check forbidden constructs
            if type(node) in self.forbidden_nodes:
                return False, f"Forbidden construct: {type(node).__name__}"
            
            # Check function calls
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                    if func_name not in self.allowed_functions:
                        return False, f"Forbidden function call: {func_name}()"
        
        return True, None
    
    def validate_move_calls(self, code: str) -> Tuple[bool, Optional[str]]:
        """
        Validate move() function calls have correct structure.
        
        Expected: move([dx, dy, dz], "constraint", stiffness)
        
        Args:
            code: Python code string
        
        Returns:
            (is_valid, error_message)
        """
        try:
            tree = ast.parse(code)
        except:
            return False, "Cannot parse code"
        
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == 'move':
                    # Check number of arguments
                    if len(node.args) != 3:
                        return False, f"move() expects 3 arguments, got {len(node.args)}"
                    
                    # Check first arg is a list/tuple
                    first_arg = node.args[0]
                    if not isinstance(first_arg, (ast.List, ast.Tuple)):
                        return False, "First argument to move() must be a list [dx, dy, dz]"
                    
                    # Check first arg has 3 elements
                    if len(first_arg.elts) != 3:
                        return False, f"Translation must have 3 elements, got {len(first_arg.elts)}"
                    
                    # Check second arg is a string
                    second_arg = node.args[1]
                    if not isinstance(second_arg, ast.Constant) or not isinstance(second_arg.value, str):
                        return False, "Second argument to move() must be a string constraint"
                    
                    # Check third arg is a number
                    third_arg = node.args[2]
                    if not isinstance(third_arg, (ast.Constant, ast.Num)):
                        return False, "Third argument to move() must be a number (stiffness)"
        
        return True, None
    
    def validate(self, code: str) -> Tuple[bool, List[str], str]:
        """
        Complete validation pipeline.
        
        Args:
            code: Raw LLM response
        
        Returns:
            (is_valid, error_messages, cleaned_code)
        """
        errors = []
        
        # Step 1: Extract code
        cleaned_code = self.extract_code_from_response(code)
        
        if not cleaned_code:
            return False, ["No code found in response"], ""
        
        # Step 2: Syntax check
        valid, error = self.validate_syntax(cleaned_code)
        if not valid:
            errors.append(error)
            return False, errors, cleaned_code
        
        # Step 3: AST validation
        valid, error = self.validate_ast(cleaned_code)
        if not valid:
            errors.append(error)
            return False, errors, cleaned_code
        
        # Step 4: move() call validation
        valid, error = self.validate_move_calls(cleaned_code)
        if not valid:
            errors.append(error)
            return False, errors, cleaned_code
        
        return True, [], cleaned_code
    
    def count_move_calls(self, code: str) -> int:
        """Count number of move() calls in code."""
        try:
            tree = ast.parse(code)
            count = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id == 'move':
                        count += 1
            return count
        except:
            return 0


print("✓ Code Validator loaded (AST-based safety checks)")
