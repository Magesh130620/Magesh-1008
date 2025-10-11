from django.db import models
from django.conf import settings

class Booking(models.Model):
    DRESS_CHOICES = [
        ('shirt', 'Shirt'),
        ('pant', 'Pant'),
        ('saree', 'Saree'),
        ('bedsheet', 'Bedsheet'),
        ('towel', 'Towel'),
        ('t-shirt', 'T-Shirt'),
        ('jeans', 'Jeans'),
        ('dhoti', 'Dhoti'),
        ('skirt', 'Skirt'),
        ('kurti', 'Kurti'),
        ('blazer', 'Blazer'),
        ('jacket', 'Jacket'),
        ('others', 'Others'),
    ]

    name = models.CharField(max_length=100)  # Removed default="Unknown"
    phone = models.CharField(max_length=15)  # Removed default="0000000000"
    dress_type = models.CharField(max_length=20, choices=DRESS_CHOICES, default='others')
    date = models.DateField(db_index=True)
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, null=True, blank=True)
    status = models.CharField(max_length=20, default="Pending", db_index=True)
    created_at = models.DateTimeField(auto_now_add=True, null=True, blank=True, db_index=True)

    def __str__(self):
        return f"{self.name} - {self.get_dress_type_display()} ({self.date})"