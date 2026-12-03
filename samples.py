"""The three test requests from the assignment."""
GOA_TRIP = ("Plan a trip from Chennai to Goa for 2 adults, 15 Jan to 18 Jan. "
            "We prefer morning flights. Hotel near Calangute Beach. Budget ₹40,000.")

SAMPLE_REQUESTS = {
    "1": GOA_TRIP,                                          # fits the budget
    "2": GOA_TRIP.replace("₹40,000", "₹12,000"),            # over budget → retries → explain
    "3": "Book a flight to Goa on 15 Jan.",                 # flight agent only
}
