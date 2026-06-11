from typing import Any, List, Union

def update_or_reset_list(current: List[Any], update: Union[List[Any], str]) -> List[Any]:
    if current is None:
        current = []
    # If we explicitly pass a Directive or a specific wrap, we can clear it
    if update == "__CLEAR__": 
        return []
    
    # Otherwise, behave like operator.add
    if isinstance(update, list):
        return current + update
    return current + [update]


from typing import Dict, Any

def merge_ticker_payloads(existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
    """
    Thread-safe state reducer that merges parallel multi-ticker dictionary payloads
    instead of overwriting the entire state slot.
    """
    # If this is the absolute first write of the turn, initialize a clean baseline dict
    if existing is None:
        existing = {}
        
    # Create a shadow copy of the existing map so we don't mutate by reference
    updated_matrix = dict(existing)
    
    # Check if the incoming payload is from our new resilient structure
    # Expected format: {"ticker": "AAPL", "sentiment_summary": "..."}
    if isinstance(incoming, dict) and "ticker" in incoming:
        ticker_key = incoming["ticker"].upper()
        # Nest the ticker data under its own unique ticker identifier key
        updated_matrix[ticker_key] = incoming
    else:
        # Fallback security line to handle standard dictionary updates smoothly
        updated_matrix.update(incoming)
        
    return updated_matrix