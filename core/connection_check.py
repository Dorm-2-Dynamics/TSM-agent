"""Probe image input and structured responses without using library media."""
import asyncio
import base64
from io import BytesIO
import secrets

from PIL import Image

from core.qwen_client import ModelClient, reply_object


async def check_connection(access):
    client = ModelClient(credential_provider=lambda: access)
    colors = secrets.SystemRandom().sample(('red', 'lime', 'blue', 'yellow'), min(2, access.max_images))
    system = ('Identify the solid color of each image in order. Use red, green, blue or yellow. '
              'Return only a JSON object with one field "colors", an array of lowercase color names.')
    content = [{'type': 'text', 'text': 'Read the images in sequence and return JSON.'}]
    for color in colors:
        image = BytesIO()
        Image.new('RGB', (128, 128), color).save(image, 'JPEG')
        data = base64.b64encode(image.getvalue()).decode('ascii')
        content.append({'type':'image_url', 'image_url':{'url':'data:image/jpeg;base64,' + data}})
    try:
        async with asyncio.timeout(75):
            text = await client._complete('connection check', system, content, len(colors), False)
    except TimeoutError:
        raise ConnectionError('The connection test timed out. Check your server and model availability.') from None
    finally:
        await client.close()
    try:
        actual = [c.strip().lower() for c in reply_object(text)['colors']]
    except (KeyError, ValueError, AttributeError, TypeError):
        raise ValueError('The model could not return the requested JSON. Choose a model that follows JSON instructions.') from None
    if actual != ['green' if color == 'lime' else color for color in colors]:
        raise ValueError('The model did not identify the test images in order. Check vision and multi-image support.')
