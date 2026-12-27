-- ClickHouse. Supply start from the patch table. Use shards 0 through 31.
-- Check repeated participant/arena rows separately before using the aggregates.
SELECT pid, cls, count() AS n, sum(x) AS xp_total, sum(d) AS damage_total,
       countIf(rn<=100) AS recent_n, sumIf(x,rn<=100) AS recent_xp
FROM (
    SELECT participantId AS pid, tankType AS cls, xp AS x, damageDealt AS d,
           row_number() OVER (PARTITION BY participantId ORDER BY day DESC, arenaId DESC) AS rn
    FROM WOT.PlayerBattleResults
    PREWHERE region='RU' AND battleMode='REGULAR' AND battleGameplay='ctf'
        AND day >= {start:Date} - INTERVAL 1 YEAR AND day < {start:Date}
    WHERE tankLevel=10 AND participantId!=0 AND arenaId!=0
        AND tankType IN ('LT','HT','MT','AT','SPG') AND participantId % 32 = {shard:UInt8}
)
GROUP BY pid, cls
