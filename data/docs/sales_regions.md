# Sales regions

The sales team groups countries into regions. A region is not stored in the database: map
`customers.country` to a region with the table below.

## Region mapping

- Home market: France.
- DACH: Germany. (Austria and Switzerland are planned but have no customers yet.)
- Benelux: Belgium.
- Iberia: Spain and Portugal.
- Italy is its own region, called Italy.

## Export markets

Every region except the home market is an export market, so export revenue is the revenue
of customers outside France.
