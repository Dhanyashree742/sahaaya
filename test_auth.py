
from app.auth import authenticate_user

result = authenticate_user(
    email="testelder2@example.com",
    password="TestPass321"
)

print("Login status:", result["status"])
print("Message:", result["message"])

if result["status"] == "success":
    print("User ID:", result["user_id"])
    print("Name:", result["name"])
    print("Role:", result["role"])
