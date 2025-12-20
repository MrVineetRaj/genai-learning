from dotenv import load_dotenv
load_dotenv()


from openai import OpenAI


from openai import OpenAI

client = OpenAI()

response = client.responses.create(
    model="gpt-4.1-mini",
    input=[{
        "role": "user",
        "content": [
            {"type": "input_text", "text": "what's in this image?"},
            {
                "type": "input_image",
                "image_url": "https://images.pexels.com/photos/7438471/pexels-photo-7438471.jpeg",
            },
        ],
    }],
)

print(response.output_text)