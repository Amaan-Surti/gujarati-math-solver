import ast
import re

def solve_equation(expr_str):
    try:
        clean_expr = expr_str.replace(" ", "")
        if not clean_expr:
            return ""
        
        # Strip leading zeros from numbers (e.g. "08" → "8") to avoid
        # Python's "leading zeros in decimal integer" syntax error.
        clean_expr = re.sub(r'\b0+(\d)', r'\1', clean_expr)
        
        # Collapse consecutive operators that are clearly invalid:
        # "--" → "+", "+-" → "-", "-+" → "-", "++" → "+"
        prev = None
        while prev != clean_expr:
            prev = clean_expr
            clean_expr = clean_expr.replace("--", "+")
            clean_expr = clean_expr.replace("+-", "-")
            clean_expr = clean_expr.replace("-+", "-")
            clean_expr = clean_expr.replace("++", "+")
            clean_expr = clean_expr.replace("**", "*")
            clean_expr = clean_expr.replace("//", "/")
        
        # Remove trailing operators
        clean_expr = clean_expr.rstrip("+-*/")
        # Remove leading operators (except unary minus)
        clean_expr = clean_expr.lstrip("+*/")
        
        if not clean_expr:
            return ""
            
        tree = ast.parse(clean_expr, mode='eval')
        
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.operator, ast.unaryop, ast.Constant, ast.Num)):
                raise ValueError("Disallowed expression")
                
        result = eval(compile(tree, '', 'eval'))
        
        if isinstance(result, float):
            if result.is_integer():
                return int(result)
            return round(result, 4)
        return result
    except Exception as e:
        return f"Error: {str(e)}"
