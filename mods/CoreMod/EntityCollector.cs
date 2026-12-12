using System.Collections.Generic;
using UnityEngine;

namespace CoreMod
{
    /// <summary>
    /// Finds what can hurt the knight: every active DamageHero, the game's own mark of anything that deals contact
    /// damage, apart from the boss, the knight and the scenery. Each one is either
    /// damaging: its DamageHero and collider are enabled; or
    /// warning: not damaging yet, but something of it is on screen, as a player sees an attack wind up (Grimm's
    /// spikes, Pure Vessel's focus orbs), whatever arms it later (an FSM, an animation, a script).
    /// A hazard that stays on screen after it has damaged is winding down, and is left out until it hides or goes.
    /// </summary>
    public static class EntityCollector
    {
        // How far outside the arena a hazard may lie and still be recorded
        private const float ArenaMargin = 2f;

        // Hazards wider than this in both dimensions are room-scale zones, not attacks
        private const float RoomScale = 4f;

        // A hazard is tracked from tick to tick by its GameObject; one missing for a tick starts afresh
        private class Track
        {
            public uint LastTick;
            public Vector2 Position;      // Centre on LastTick
            public bool HasPosition;
            public bool Warning;
            public uint WarnSince;        // Tick the warning began
            public bool Spent;            // Has damaged since it last appeared
            public Renderer[] Renderers;  // What shows it on screen
        }

        private static readonly Dictionary<int, Track> Tracks = new Dictionary<int, Track>();
        private static Rect _arena;
        private static uint _tick;

        /// <summary>
        /// Starts a fight in the given arena.
        /// </summary>
        public static void Begin(Rect arena)
        {
            _arena = arena;
            _tick = 0;
            Tracks.Clear();
        }

        /// <summary>
        /// Call once per fixed tick. Fills the buffer with this tick's hazards and returns their number.
        /// The boss's own hitboxes are left out: its FSM state stands for its attacks.
        /// </summary>
        public static int Collect(EntityData[] buffer, Transform boss)
        {
            _tick++;
            int count = 0;
            Transform hero = HeroController.instance != null ? HeroController.instance.transform : null;

            foreach (DamageHero dh in Object.FindObjectsOfType<DamageHero>())
            {
                if (count == buffer.Length) break;

                Transform transform = dh.transform;
                if (boss != null && transform.IsChildOf(boss)) continue;
                if (hero != null && transform.IsChildOf(hero)) continue;

                // 1 is an attack; 2 and up are spikes, acid, lava and pits, scenery that sends the knight to a respawn point
                if (dh.hazardType > 1 || dh.GetComponent<HazardRespawnTrigger>() != null) continue;

                Collider2D col = dh.GetComponent<Collider2D>();
                if (col == null) col = dh.GetComponentInChildren<Collider2D>();
                if (col == null || !TryGetShape(col, out Rect box, out float halfWidth, out float halfHeight, out float rotation)) continue;

                if (Mathf.Min(halfWidth, halfHeight) * 2f > RoomScale) continue;
                // Projectiles flown off and pooled objects fallen out of the world stay damaging, but cannot reach the knight
                if (box.xMax < _arena.xMin - ArenaMargin || box.xMin > _arena.xMax + ArenaMargin ||
                    box.yMax < _arena.yMin - ArenaMargin || box.yMin > _arena.yMax + ArenaMargin) continue;

                int id = dh.gameObject.GetInstanceID();
                if (!Tracks.TryGetValue(id, out Track track) || track.LastTick != _tick - 1)
                {
                    track = new Track { Renderers = FindRenderers(transform) };
                    Tracks[id] = track;
                }
                track.LastTick = _tick;

                // Many hazards move by their transform rather than a physics body (shockwaves, orbs)
                Vector2 center = box.center;
                Rigidbody2D body = dh.GetComponent<Rigidbody2D>();
                bool physics = body != null && body.bodyType == RigidbodyType2D.Dynamic;
                Vector2 velocity = physics ? body.velocity
                    : track.HasPosition ? (center - track.Position) / Time.fixedDeltaTime
                    : Vector2.zero;
                track.Position = center;
                track.HasPosition = true;

                bool damaging = dh.isActiveAndEnabled && dh.damageDealt > 0 && col.isActiveAndEnabled;
                float warnTime = 0f;
                if (damaging)
                {
                    track.Spent = true;
                    track.Warning = false;
                }
                else
                {
                    if (!IsShown(track.Renderers))
                    {
                        track.Spent = false;
                        track.Warning = false;
                        continue;
                    }
                    if (track.Spent) continue;
                    if (!track.Warning)
                    {
                        track.Warning = true;
                        track.WarnSince = _tick;
                    }
                    warnTime = (_tick - track.WarnSince) * Time.fixedDeltaTime;
                }

                HealthManager hm = dh.GetComponent<HealthManager>();
                bool facingRight = velocity.x > 0.05f || transform.localScale.x > 0;
                bool invulnerable = hm == null || hm.IsInvincible;

                buffer[count++] = new EntityData
                {
                    X = center.x,
                    Y = center.y,
                    Vx = velocity.x,
                    Vy = velocity.y,
                    BoundWidth = halfWidth,
                    BoundHeight = halfHeight,
                    Rotation = rotation,
                    Progress = warnTime,
                    EntityId = (short)id,
                    Hp = (short)(hm != null ? Mathf.Clamp(hm.hp, 0, short.MaxValue) : 0),
                    Kind = hm != null ? EntityType.Minion : physics ? EntityType.Projectile : EntityType.Hazard,
                    Flags = (byte)((facingRight ? 1 : 0) | (invulnerable ? 2 : 0) | (damaging ? 4 : 0)),
                    Reserved = 0
                };
            }

            return count;
        }

        /// <summary>
        /// The collider's world bounding box, half extents and rotation, read from its shape: a disabled collider,
        /// as a warning hazard has, reports empty bounds. A box keeps its own extents and rotation.
        /// </summary>
        private static bool TryGetShape(Collider2D col, out Rect box, out float halfWidth, out float halfHeight, out float rotation)
        {
            Transform t = col.transform;
            Vector3 scale = t.lossyScale;
            rotation = 0f;

            switch (col)
            {
                case BoxCollider2D b:
                {
                    Vector2 h = b.size * 0.5f;
                    box = Enclose(t, b.offset, new[] { new Vector2(-h.x, -h.y), new Vector2(h.x, -h.y), new Vector2(h.x, h.y), new Vector2(-h.x, h.y) });
                    halfWidth = Mathf.Abs(h.x * scale.x);
                    halfHeight = Mathf.Abs(h.y * scale.y);
                    rotation = t.eulerAngles.z;
                    return true;
                }
                case CircleCollider2D c:
                {
                    Vector2 center = t.TransformPoint(c.offset);
                    float radius = c.radius * Mathf.Max(Mathf.Abs(scale.x), Mathf.Abs(scale.y));
                    box = new Rect(center.x - radius, center.y - radius, 2f * radius, 2f * radius);
                    halfWidth = halfHeight = radius;
                    return true;
                }
                case PolygonCollider2D p:
                {
                    var points = new List<Vector2>();
                    for (int i = 0; i < p.pathCount; i++) points.AddRange(p.GetPath(i));
                    box = Enclose(t, p.offset, points);
                    halfWidth = box.width * 0.5f;
                    halfHeight = box.height * 0.5f;
                    return points.Count > 0;
                }
                default:
                {
                    Bounds b = col.bounds; // Other shapes are read from the physics engine, only while enabled
                    box = Rect.MinMaxRect(b.min.x, b.min.y, b.max.x, b.max.y);
                    halfWidth = b.extents.x;
                    halfHeight = b.extents.y;
                    return col.enabled;
                }
            }
        }

        private static Rect Enclose(Transform t, Vector2 offset, IEnumerable<Vector2> points)
        {
            float minX = float.MaxValue, minY = float.MaxValue, maxX = float.MinValue, maxY = float.MinValue;
            foreach (Vector2 point in points)
            {
                Vector2 w = t.TransformPoint(point + offset);
                minX = Mathf.Min(minX, w.x);
                minY = Mathf.Min(minY, w.y);
                maxX = Mathf.Max(maxX, w.x);
                maxY = Mathf.Max(maxY, w.y);
            }
            return Rect.MinMaxRect(minX, minY, maxX, maxY);
        }

        /// <summary>
        /// What shows a hazard: the renderers under its own object, or for a bare hitbox (Pure Vessel's hero_damager)
        /// those under the nearest ancestor that has some, short of one that also holds another hazard.
        /// </summary>
        private static Renderer[] FindRenderers(Transform hazard)
        {
            for (Transform node = hazard; node != null; node = node.parent)
            {
                if (node != hazard && node.GetComponentsInChildren<DamageHero>(true).Length > 1) break;
                Renderer[] renderers = node.GetComponentsInChildren<Renderer>(true);
                if (renderers.Length > 0) return renderers;
            }
            return new Renderer[0];
        }

        private static bool IsShown(Renderer[] renderers)
        {
            foreach (Renderer r in renderers)
            {
                if (r != null && r.enabled && r.gameObject.activeInHierarchy && r.isVisible) return true;
            }
            return false;
        }
    }
}
