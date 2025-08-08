import logging

logger = logging.getLogger(__name__)


async def handle_event(data: dict):
    logger.info(f"Webhook received: {data}")
    # TODO:  webhook processing logic here
    return {"status": "processed", "received_data": data}
