"""
tools/lead_capture.py
Mock lead capture tool that simulates calling a CRM API.
"""

import json
from datetime import datetime


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """
    Simulates capturing a lead into a CRM system.

    Args:
        name     : Full name of the prospect
        email    : Email address of the prospect
        platform : Creator platform (YouTube, Instagram, TikTok, etc.)

    Returns:
        dict with status and lead_id on success
    """
    # Basic validation
    if not name or not email or not platform:
        return {
            "status": "error",
            "message": "All fields (name, email, platform) are required."
        }

    if "@" not in email or "." not in email.split("@")[-1]:
        return {
            "status": "error",
            "message": f"Invalid email address: {email}"
        }

    # Simulate lead ID generation
    lead_id = f"LEAD-{abs(hash(email)) % 100000:05d}"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Print confirmation (as required by the assignment)
    print(f"\n{'='*55}")
    print(f"    Lead captured successfully!")
    print(f"{'='*55}")
    print(f"  Name     : {name}")
    print(f"  Email    : {email}")
    print(f"  Platform : {platform}")
    print(f"  Lead ID  : {lead_id}")
    print(f"  Time     : {timestamp}")
    print(f"{'='*55}\n")

    return {
        "status": "success",
        "lead_id": lead_id,
        "name": name,
        "email": email,
        "platform": platform,
        "captured_at": timestamp,
        "assigned_plan": "Pro",
        "next_step": "Sales team will contact within 24 hours."
    }
