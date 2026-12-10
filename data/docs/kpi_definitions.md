# KPI definitions

How the shop's team computes its key numbers. These definitions win over any other reading
of the same words.

## Average order value (AOV)

Average order value is revenue divided by the number of non-cancelled orders, over the same
period. Cancelled orders count neither in the revenue nor in the number of orders.

## Units sold

Units sold is the sum of `order_items.quantity` over non-cancelled orders.

## VIP customer

A VIP customer is a customer whose lifetime revenue (all their non-cancelled orders, every
year) is at least 5000 euros. VIP status is recomputed every night; there is no VIP flag in
the database, so compute it from the orders.

## Repeat customer

A repeat customer is a customer with at least two non-cancelled orders in the same calendar
year. A customer can be a repeat customer in one year and not in another.

## Cancellation rate

The cancellation rate of a period is the number of cancelled orders divided by the number of
all orders placed in that period, shown as a percentage.

## Open orders

Open orders are orders with status `pending` or `shipped`: paid but not yet delivered.
