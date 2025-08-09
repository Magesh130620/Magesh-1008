from datetime import date
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from .forms import BookingForm
from .models import Booking

# Public: Anyone can create a booking
def create_booking(request):
    if request.method == 'POST':
        form = BookingForm(request.POST)
        if form.is_valid():
            booking = form.save(commit=False)
            # If user is logged in, attach user; else, booking remains anonymous
            if request.user.is_authenticated:
                booking.user = request.user
            booking.save()
            messages.success(request, "Booking created successfully!")
            return redirect('bookings:booking_success', booking_id=booking.id)
        else:
            messages.error(request, "Form errors: " + str(form.errors))
    else:
        form = BookingForm()
    return render(request, 'bookings/booking_form.html', {'form': form})

# Private: Only logged-in users can view their bookings
@login_required
def booking_list(request):
    bookings = Booking.objects.filter(user=request.user)
    # Optionally, update status automatically based on the laundry date
    for booking in bookings:
        if booking.date < date.today() and booking.status != "Finished":
            booking.status = "Finished"
            booking.save()
    return render(request, 'bookings/booking_list.html', {'bookings': bookings})

# Public: Display booking details after creation
def booking_success(request, booking_id):
    booking = get_object_or_404(Booking, id=booking_id)
    return render(request, 'bookings/booking_success.html', {'booking': booking})

# Login view for authentication
def login_view(request):
    if request.method == "POST":
        username = request.POST.get("username")
        password = request.POST.get("password")
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            messages.success(request, "Login Successful!")
            return redirect('bookings:booking_list')
        else:
            messages.error(request, "Invalid username or password.")
    return render(request, 'bookings/login.html')

# Logout view to end the session
def logout_view(request):
    logout(request)
    messages.success(request, "Logged out successfully!")
    return redirect('bookings:login')