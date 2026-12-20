
from app.admin import (
    get_pending_users,
    approve_user,
    reject_user
)

ADMIN_ID = 99

try:
    print("\n--- Pending Registrations ---")

    pending_users = get_pending_users(ADMIN_ID)

    if pending_users:
        for user in pending_users:
            print(user)
    else:
        print("No pending registrations.")

except PermissionError as error:
    print("Permission error:", error)

except Exception as error:
    print("Error:", error)
