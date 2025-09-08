import logging
import traceback
from twilio.rest import Client
from os import environ

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class TwilioCallAPI:
    def __init__(self):
        self.client = Client(
            environ.get("TWILIO_ACCOUNT_SID"), environ.get("TWILIO_AUTH_TOKEN")
        )
        self.whatsapp_number = environ.get(
            "TWILIO_WHATSAPP_NUMBER", "whatsapp:+918792545635"
        )
        self.voice_number = environ.get("TWILIO_VOICE_NUMBER", "+918792545635")

    def make_call(self, to_number: str, webhook_url: str) -> str:
        try:
            call = self.client.calls.create(
                to=to_number, from_=self.voice_number, url=webhook_url, method="POST"
            )
            logger.info(f"Call initiated: {call.sid}")
            return call.sid
        except Exception as e:
            logger.error(f"Failed to initiate call: {e}\n{traceback.format_exc()}")
            raise

    def send_whatsapp_message(self, to_number: str, body: str):
        try:
            message = self.client.messages.create(
                body=body, from_=self.whatsapp_number, to=to_number
            )
            logger.info(f"WhatsApp message sent: {message.sid}")
        except Exception as e:
            logger.error(
                f"Failed to send WhatsApp message: {e}\n{traceback.format_exc()}"
            )
