import logging
import smtplib
from email.message import EmailMessage
from django.conf import settings

logger = logging.getLogger(__name__)

def send_email_notification(subject, message):
    """
    Send email notification for critical errors.
    
    Args:
        subject (str): Email subject
        message (str): Email message body
        
    Returns:
        bool: True if email was sent successfully, False otherwise
    """
    if not hasattr(settings, 'NOTIFICATION_EMAIL'):
        logger.error("NOTIFICATION_EMAIL not configured in settings")
        return False
    
    try:
        msg = EmailMessage()
        msg.set_content(message)
        msg['Subject'] = f"Trading Bot Alert: {subject}"
        msg['From'] = settings.EMAIL_HOST_USER
        msg['To'] = settings.NOTIFICATION_EMAIL
        
        with smtplib.SMTP(settings.EMAIL_HOST, settings.EMAIL_PORT) as server:
            if settings.EMAIL_USE_TLS:
                server.starttls()
            server.login(settings.EMAIL_HOST_USER, settings.EMAIL_HOST_PASSWORD)
            server.send_message(msg)
        
        logger.info(f"Sent notification email: {subject}")
        return True
    except Exception as e:
        logger.error(f"Failed to send notification email: {e}")
        return False

def notify_critical_error(error_message, context=None):
    """
    Send notification for critical errors.
    
    Args:
        error_message (str): The error message
        context (str, optional): Context where the error occurred
        
    Returns:
        bool: True if notification was sent successfully, False otherwise
    """
    subject = "Critical Error"
    
    if context:
        subject = f"{subject} in {context}"
    
    message = f"Critical error occurred in the trading bot:\n\n{error_message}"
    
    # Log the error
    logger.critical(f"{subject}: {error_message}")
    
    # Send email notification
    return send_email_notification(subject, message)

def notify_warning(warning_message, context=None):
    """
    Send notification for warnings.
    
    Args:
        warning_message (str): The warning message
        context (str, optional): Context where the warning occurred
        
    Returns:
        bool: True if notification was sent successfully, False otherwise
    """
    subject = "Warning"
    
    if context:
        subject = f"{subject} in {context}"
    
    message = f"Warning in the trading bot:\n\n{warning_message}"
    
    # Log the warning
    logger.warning(f"{subject}: {warning_message}")
    
    # Send email notification
    return send_email_notification(subject, message)

def notify_system_status(status_message):
    """
    Send notification about system status.
    
    Args:
        status_message (str): The status message
        
    Returns:
        bool: True if notification was sent successfully, False otherwise
    """
    subject = "System Status"
    message = f"Trading bot system status update:\n\n{status_message}"
    
    # Log the status
    logger.info(f"System Status: {status_message}")
    
    # Send email notification
    return send_email_notification(subject, message)