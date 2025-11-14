import os
from fastapi import HTTPException
from dotenv import load_dotenv
import boto3
from botocore.exceptions import ClientError

# ✅ Load environment variables
load_dotenv()

AWS_REGION_EMAIL = os.getenv("AWS_REGION_EMAIL")
AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_KEY")

# ✅ Initialize SES client globally with credentials
ses_client = boto3.client(
    "ses",
    region_name=AWS_REGION_EMAIL,
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY
)


#######################################################
# ✅ Function: Send Email via SES
#######################################################
def send_email(
    name, email, phone, company, created_at,
    notify_email="donotreply@margsoft.in", recipient_email="admin@margsoft.in"
):
    """
    Sends a notification email via AWS SES when a new chatbot lead is received.
    """
    try:
        subject = f"New Chatbot Lead: {name}"
        body_html = f"""
        <h3>New Chatbot Lead Received</h3>
        <p><b>Name:</b> {name}</p>
        <p><b>Email:</b> {email}</p>
        <p><b>Phone:</b> {phone}</p>
        <p><b>Company:</b> {company}</p>
        <p><i>Submitted at {created_at} (UTC)</i></p>
        """

        # ✅ Use the global SES client (with credentials)
        response = ses_client.send_email(
            Source=notify_email,  # Must be a verified SES email
            Destination={"ToAddresses": [recipient_email]},
            Message={
                "Subject": {"Data": subject, "Charset": "UTF-8"},
                "Body": {"Html": {"Data": body_html, "Charset": "UTF-8"}}
            }
        )

        print("📧 Notification email sent successfully.")
        return {"message": "✅ Email sent successfully.", "response": response}

    except ClientError as e:
        print(f"❌ SES Error: {e.response['Error']['Message']}")
        return {"error": f"SES Error: {e.response['Error']['Message']}"}
    except Exception as e:
        print(f"❌ Unexpected error while sending email: {e}")
        return {"error": str(e)}
