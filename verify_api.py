import httpx
import asyncio

async def test_api():
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000") as client:
        # 1. Health check
        try:
            resp = await client.get("/health")
            print("Health:", resp.json())
        except Exception as e:
            print(f"Server not running? Error: {e}")
            return

        # 2. Create User
        user_data = {
            "name": "John Doe",
            "age": 25,
            "identity_card_no": "ABC123456",
            "has_reading_disability": False,
            "uses_glasses": True
        }
        resp = await client.post("/users", json=user_data)
        user = resp.json()
        print("User Created:", user)
        user_id = user["id"]

        # 3. Get Random Passage
        resp = await client.get("/passages/random?is_bionic=true")
        passage = resp.json()
        print("Passage (Bionic):", passage["title"])
        passage_id = passage["id"]

        # 4. Get Questions
        resp = await client.get(f"/passages/{passage_id}/questions")
        questions = resp.json()
        print(f"Questions for passage {passage_id}: Found {len(questions)}")

        # 5. Submit Session
        session_data = {
            "user_id": user_id,
            "passage_id": passage_id,
            "is_bionic": True,
            "time_taken_seconds": 30.0,
            "answers": [
                {"question_id": questions[0]["id"], "selected_option": "b"},
                {"question_id": questions[1]["id"], "selected_option": "b"}
            ],
            "browser": "Chrome",
            "screen_resolution": "1920x1080",
            "device_details": "Desktop"
        }
        resp = await client.post("/sessions", json=session_data)
        session_result = resp.json()
        print("Session Result:", session_result)

if __name__ == "__main__":
    asyncio.run(test_api())
