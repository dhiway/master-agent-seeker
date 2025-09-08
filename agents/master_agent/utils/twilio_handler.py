import logging
import traceback
from twilio.rest import Client
from os import environ

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class TwilioCallAPI:
    def __init__(self):
        self.account_sid = environ.get("TWILIO_ACCOUNT_SID")
        self.auth_token = environ.get("TWILIO_AUTH_TOKEN")
        self.voice_number = environ.get("TWILIO_VOICE_NUMBER")
        self.whatsapp_number = environ.get("TWILIO_WHATSAPP_NUMBER")

        if not all(
            [self.account_sid, self.auth_token, self.voice_number, self.whatsapp_number]
        ):
            missing = [
                k
                for k, v in [
                    ("TWILIO_ACCOUNT_SID", self.account_sid),
                    ("TWILIO_AUTH_TOKEN", self.auth_token),
                    ("TWILIO_VOICE_NUMBER", self.voice_number),
                    ("TWILIO_WHATSAPP_NUMBER", self.whatsapp_number),
                ]
                if not v
            ]
            logger.error(f"Missing environment variables: {missing}")
            raise ValueError(f"Missing environment variables: {missing}")

        self.client = Client(self.account_sid, self.auth_token)
        logger.debug(
            f"TwilioCallAPI initialized with voice_number={self.voice_number}, whatsapp_number={self.whatsapp_number}"
        )

    def make_call(self, to_number: str, webhook_url: str) -> str:
        try:
            call = self.client.calls.create(
                to=to_number, from_=self.voice_number, url=webhook_url, method="POST"
            )
            logger.info(f"Call initiated: {call.sid}")
            return call.sid
        except Exception as e:
            logger.error(
                f"Failed to initiate call to {to_number}: {e}\n{traceback.format_exc()}"
            )
            raise

    def send_whatsapp_message(self, to_number: str, body: str) -> str:
        try:
            # Ensure to_number is formatted for WhatsApp
            to_number = f"whatsapp:{to_number.lstrip('whatsapp:')}"
            message = self.client.messages.create(
                body=body, from_=self.whatsapp_number, to=to_number
            )
            logger.info(f"WhatsApp message sent: {message.sid}")
            return message.sid
        except Exception as e:
            logger.error(
                f"Failed to send WhatsApp message to {to_number}: {e}\n{traceback.format_exc()}"
            )
            raise
