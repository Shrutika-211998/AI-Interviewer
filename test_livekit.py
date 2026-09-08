import os
import asyncio

from dotenv import load_dotenv
from livekit import api

load_dotenv()


async def main():
    lk = api.LiveKitAPI(
        url=os.getenv("LIVEKIT_URL"),
        api_key=os.getenv("LIVEKIT_API_KEY"),
        api_secret=os.getenv("LIVEKIT_API_SECRET"),
    )

    try:
        print("Calling LiveKit Cloud API...")

        response = await lk.room.list_rooms(api.ListRoomsRequest())

        print("LiveKit authentication OK")
        print(f"Rooms found: {len(response.rooms)}")

    finally:
        await lk.aclose()


if __name__ == "__main__":
    asyncio.run(main())