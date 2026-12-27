-- ClickHouse. Run separately for each version. Keep all output private.
WITH arenas AS (
        WITH tankTypesByTeam[1] AS c1, tankTypesByTeam[2] AS c2,
             tankTagsByTeam[1] AS m1, tankTagsByTeam[2] AS m2,
             tankLevelsByTeam[1] AS l1, tankLevelsByTeam[2] AS l2
        SELECT arenaId, sourceEventId, day, arenaTag, winnerTeam, maxHealthByTeam,
               arraySort(arrayZip(c1,m1)) first, arraySort(arrayZip(c2,m2)) second FROM WOT.ArenaBattleResults
        PREWHERE region='RU' AND battleMode='REGULAR' AND battleGameplay='ctf'
             AND day BETWEEN {start:Date} AND {end:Date}
             AND arenaTag IN ('spaces/05_prohorovka',
                'spaces/04_himmelsdorf',
                'spaces/35_steppes',
                'spaces/02_malinovka',
                'spaces/14_siegfried_line',
                'spaces/45_north_america',
                'spaces/500_stalingrad',
                'spaces/112_eiffel_tower_ctf',
                'spaces/08_ruinberg')
        WHERE gameVersion={version:String} AND arenaId!=0 AND duration>0 AND winnerTeam IN (0,1,2)
          AND length(killsByTeam)=2 AND arrayMax(killsByTeam)<=15 AND length(survivorsByTeam)=2
          AND length(maxHealthByTeam)=2 AND arrayMin(maxHealthByTeam)>0
          AND length(tankTypesByTeam)=2 AND length(tankLevelsByTeam)=2 AND length(tankTagsByTeam)=2
          AND length(c1)=15 AND length(c2)=15 AND length(m1)=15 AND length(m2)=15
          AND NOT has(m1,'') AND NOT has(m2,'') AND hasAll(['LT','MT','HT','AT','SPG'],c1)
          AND hasAll(['LT','MT','HT','AT','SPG'],c2) AND arraySort(c1)=arraySort(c2)
          AND length(l1)=15 AND length(l2)=15
          AND arrayMin(l1)=10 AND arrayMax(l1)=10 AND arrayMin(l2)=10 AND arrayMax(l2)=10
        ORDER BY arenaId, sourceEventId LIMIT 1 BY arenaTag, arenaId
)
SELECT a.arenaId AS arena_id, a.arenaTag AS map_tag, a.day AS day,
       a.winnerTeam AS winner, a.maxHealthByTeam[1] AS hp1, a.maxHealthByTeam[2] AS hp2,
       e.pids, e.sides, e.classes, e.models
FROM (
    SELECT id, arenaId, arenaTag, `playersResults.bdid` AS pids,
           `playersResults.team` AS sides, `playersResults.tankType` AS classes,
           `playersResults.tankTag` AS models
    FROM WOT.Event_OnBattleResult
    PREWHERE region='RU' AND dateTime >= {start:Date}-1 AND dateTime < {end:Date}+2
    WHERE gameVersion={version:String} AND id IN (SELECT sourceEventId FROM arenas)
) AS e
INNER JOIN arenas AS a ON a.sourceEventId=e.id AND a.arenaId=e.arenaId AND a.arenaTag=e.arenaTag
WHERE length(pids)=30 AND arrayUniq(pids)=30 AND NOT has(pids,0)
  AND arraySort(arrayFilter((p,t)->t=1,arrayZip(classes,models),sides))=a.first
  AND arraySort(arrayFilter((p,t)->t=2,arrayZip(classes,models),sides))=a.second
