import asyncio
from database import AsyncSessionLocal, init_db
from models import Passage, Question

async def seed_data():
    await init_db()
    async with AsyncSessionLocal() as session:
        # Passage 1
        p1 = Passage(
            title="The Future of Renewable Energy",
            content="Renewable energy sources such as solar, wind, and hydroelectric power are becoming increasingly important in the global effort to combat climate change. As technology advances, the cost of producing clean energy continues to drop, making it more accessible to developing nations. Governments around the world are setting ambitious targets to reach net-zero emissions by 2050. This transition requires significant investment in infrastructure and a shift away from fossil fuels.",
            word_count=74,
            is_summary=True
        )
        session.add(p1)
        await session.flush()

        q1_1 = Question(
            passage_id=p1.id,
            question_text="What is the main goal mentioned in the text regarding climate change?",
            option_a="Increasing fossil fuel production",
            option_b="Reaching net-zero emissions by 2050",
            option_c="Reducing the use of solar power",
            option_d="Building more coal plants",
            correct_answer="b"
        )
        q1_2 = Question(
            passage_id=p1.id,
            question_text="Why is clean energy becoming more accessible to developing nations?",
            option_a="Because technology is getting older",
            option_b="Because the cost of production is dropping",
            option_c="Because fossil fuels are getting cheaper",
            option_d="Because of decreased investment",
            correct_answer="b"
        )
        session.add_all([q1_1, q1_2])

        # Passage 2
        p2 = Passage(
            title="Advancements in Artificial Intelligence",
            content="Artificial Intelligence (AI) is transforming various industries, from healthcare to finance. In healthcare, AI algorithms are being used to diagnose diseases with high accuracy, often surpassing human capabilities in specific tasks like image analysis. In the financial sector, AI helps in detecting fraudulent transactions and optimizing investment strategies. However, the rise of AI also raises ethical concerns regarding data privacy and job displacement, necessitating robust regulatory frameworks.",
            word_count=77,
            is_summary=True
        )
        session.add(p2)
        await session.flush()

        q2_1 = Question(
            passage_id=p2.id,
            question_text="In which field is AI mentioned to surpass human capabilities in image analysis?",
            option_a="Finance",
            option_b="Agriculture",
            option_c="Healthcare",
            option_d="Transport",
            correct_answer="c"
        )
        q2_2 = Question(
            passage_id=p2.id,
            question_text="What ethical concern is mentioned regarding the rise of AI?",
            option_a="Improved diagnostic accuracy",
            option_b="Data privacy and job displacement",
            option_c="Optimization of investments",
            option_d="Increased transparency",
            correct_answer="b"
        )
        session.add_all([q2_1, q2_2])

        await session.commit()
        print("Database seeded successfully.")

if __name__ == "__main__":
    asyncio.run(seed_data())
