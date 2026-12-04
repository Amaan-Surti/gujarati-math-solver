import statistics

def assemble_equation(predictions):
    if not predictions:
        return ""
        
    GUJ_TO_INT = {'0':'0', '1':'1', '2':'2', '3':'3', '4':'4', '5':'5', '6':'6', '7':'7', '8':'8', '9':'9'}
    OP_MAP = {'+':'+', '-':'-', 'x':'*', '÷':'/'}
    
    # Compute median character width to judge gaps
    widths = [p['w'] for p in predictions]
    median_w = statistics.median(widths) if widths else 30
    
    # Gap threshold: if the space between two consecutive bounding boxes
    # exceeds this fraction of the median character width, treat them as
    # separate tokens even if both are digits. Since the user is spacing things
    # out "not at all close", we can increase this to 1.0 safely.
    GAP_RATIO = 1.0
    gap_threshold = median_w * GAP_RATIO
    
    expr_tokens = []
    current_number = ""
    last_right_edge = None  # x + w of the previous prediction
    
    for p in predictions:
        lbl = p['label']
        is_digit = lbl in GUJ_TO_INT
        
        # Compute gap from previous character
        if last_right_edge is not None:
            gap = p['x'] - last_right_edge
        else:
            gap = 0
        
        if is_digit:
            # If we already have digits accumulated and the gap is small,
            # this digit is part of the same multi-digit number (e.g. 5 and 0 → 50).
            # If the gap is large, flush the accumulated number first.
            if current_number != "" and gap > gap_threshold:
                expr_tokens.append(current_number)
                current_number = ""
            current_number += GUJ_TO_INT[lbl]
        else:
            if current_number:
                expr_tokens.append(current_number)
                current_number = ""
            expr_tokens.append(OP_MAP.get(lbl, lbl))
        
        last_right_edge = p['x'] + p['w']
        
    if current_number:
        expr_tokens.append(current_number)
        
    return " ".join(expr_tokens)

def get_gujarati_equation(predictions):
    GUJ_MAP = {'0':'૦', '1':'૧', '2':'૨', '3':'૩', '4':'૪', '5':'૫', '6':'૬', '7':'૭', '8':'૮', '9':'૯', '+':'+', '-':'-', 'x':'×', '÷':'÷'}
    return " ".join([GUJ_MAP.get(p['label'], p['label']) for p in predictions])
