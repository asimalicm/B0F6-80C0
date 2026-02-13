import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Initialize the Gemini client
client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))

# System instruction - gives the AI its personality/role
SYSTEM_INSTRUCTION = """You are a helpful AI assistant. 
You answer questions clearly and concisely. 
If you don't know something, you say so."""

# Store conversation history
chat_history = []

def count_words():
    """
    Count total words exchanged in chat_history.
    Splits each message's text on whitespace and sums the lengths.
    """
    total = 0
    for msg in chat_history:
        text = msg['parts'][0]['text']
        total += len(text.split())
    return total

def chat(user_message):
    """
    Send a message to Gemini and get a streaming response.
    
    Args:
        user_message (str): The user's input message
    
    Returns:
        str: The AI's complete response
    """
    # Add user message to history
    chat_history.append({
        'role': 'user',
        'parts': [{'text': user_message}]
    })
   
    # Create the full conversation context
    # System instruction + all previous messages
    full_history = [
        {'role': 'user', 'parts': [{'text': SYSTEM_INSTRUCTION}]},
        {'role': 'model', 'parts': [{'text': 'Understood. I will follow these instructions.'}]}
    ] + chat_history
    
    print("\nAssistant: ", end="", flush=True)
    
    # Call Gemini API with streaming
    response_text = ""
    
    try:
        response = client.models.generate_content_stream(
            model='gemini-2.5-flash',
            contents=full_history
        )
        
        # Print response as it streams in
        for chunk in response:
            if chunk.text:
                print(chunk.text, end="", flush=True)
                response_text += chunk.text
        
        print()  # New line after response
        
    except Exception as e:
        error_msg = f"Error: {str(e)}"
        print(error_msg)
        response_text = error_msg
    
    # Add AI response to history
    chat_history.append({
        'role': 'model',
        'parts': [{'text': response_text}]
    })
    
    return response_text

def save_conversation():
    """
    Save the entire chat_history to chat_log.txt.
    Each message is written as "You: ..." or "Assistant: ..." for easy reading.
    """
    with open('chat_log.txt', 'w') as f:
        for msg in chat_history:
            role = msg['role']
            text = msg['parts'][0]['text']
            label = "You" if role == 'user' else "Assistant"
            f.write(f"{label}: {text}\n\n")

def main():
    """
    Main loop - keeps the chat running until user types 'quit'
    """
    print("=" * 50)
    print("AI CHAT CLI - Type 'quit' to exit")
    print("=" * 50)
    
    while True:
        # Get user input
        user_input = input("\nYou: ").strip()
        
        # Exit condition
        if user_input.lower() in ['quit', 'exit', 'q']:
            save_conversation()
            print("\nGoodbye! Conversation saved to chat_log.txt")
            break
        
        # Skip empty messages
        if not user_input:
            continue
        if user_input.lower() == "/clear":
            chat_history.clear()
            print("Chat history cleared.")
            continue
        # Get AI response
        chat(user_input)
        # Show word count after each turn
        print(f"[Total words exchanged: {count_words()}]")

if __name__ == "__main__":
    main()