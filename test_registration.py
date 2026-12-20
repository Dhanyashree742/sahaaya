
from app.registration import register_user

try:
    user_id = register_user(
        email="testelder2@example.com",
        name="Test Elder 2",
        password="TestPass321",
        role="elderly",
        phone="9876543222"
    )

    print("Registration successful!")
    print("New User ID:", user_id)
    print("Account status: Pending approval")

except Exception as error:
    print("Registration failed:", error)
